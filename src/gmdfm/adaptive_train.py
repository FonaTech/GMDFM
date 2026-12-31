"""Versioned training and recording for adaptive JEPA. All tests are external."""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .adaptive import (
    REPLAY,
    Branch,
    Gate,
    alignment,
    replay_rates,
    supervised,
    weighted,
)
from .batches import BatchStream, build_pools
from .jepa import EMA, checkpt, minibatch_hash, update
from .model import SharedDynamics, save_model, weight_id
from .sources import sha
from .train import WEIGHT, parts, sync, validation


def source():
    return {
        k: sha(Path(__file__).with_name(k + ".py"))
        for k in (
            "adaptive",
            "adaptive_train",
            "jepa",
            "train",
            "batches",
            "model",
            "data",
            "features",
            "dynamics",
            "sources",
        )
    }


def dump(obj, f):
    Path(f).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read(f):
    return json.loads(Path(f).read_text())


def rows(f):
    return [json.loads(s) for s in Path(f).read_text().splitlines()]


def append(obj, f):
    with Path(f).open("a") as stream:
        stream.write(json.dumps(obj, allow_nan=False) + "\n")


def source_rates(cfg, parent):
    if cfg.policy not in REPLAY:
        if parent is not None:
            raise ValueError("Only controls accept a reference run")
        return None, None
    if parent is None:
        raise ValueError("Missing --auto-trace directory")
    base = Path(parent)
    compare = read(base / "model.json")
    file = base / "rates.jsonl"
    if compare["adaptive"]["settings"] != asdict(replace(cfg, policy="auto")) or compare[
        "adaptive"
    ]["trace"] != sha(file):
        raise ValueError("Wrong auto trace for this training configuration")
    return replay_rates(rows(file), cfg), sha(file)


def summary(traj, keys, steps):
    out = {}
    for k in keys:
        w = np.concatenate([np.full(q["end"] - q["start"] + 1, q["rates"][k]) for q in traj])
        if len(w) != steps:
            raise ValueError("Missing updates")
        on = w > 0.0
        out[k] = dict(
            mean=float(w.mean()),
            active=int(on.sum()),
            disabled=int((~on).sum()),
            stops=int((on[:-1] & ~on[1:]).sum()),
            restarts=int((~on[:-1] & on[1:]).sum()),
            maximum=float(w.max()),
        )
    return out


def fit(
    cfg, folder, cache="cache", device="cpu", parent=None, pools=None, keep_aux=False, monitor=True
):
    folder = Path(folder)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    controls, ref = source_rates(cfg, parent)
    folder.mkdir(exist_ok=False, parents=True)
    digest = sha(Path(cache) / "manifest.json")
    code = source()
    dump(
        dict(settings=asdict(cfg), cache=digest, source=code, derived_from=ref),
        folder / "recipe.json",
    )
    if pools is None:
        pools = (
            build_pools(cache, "train", cfg.domains),
            build_pools(cache, "val", cfg.domains) if monitor else None,
        )
    seed, steps = cfg.seed, cfg.steps
    torch.manual_seed(seed)
    m = SharedDynamics().to(device)
    initial = weight_id(m)
    branch = Branch(m, cfg) if cfg.active else None
    gate = Gate(cfg) if cfg.probing else None
    stream = BatchStream(pools[0], seed + 743, device, True)
    sizes = cfg.sizes
    keys = cfg.keys
    params = list(m.parameters()) + ([] if branch is None else list(branch.head.parameters()))
    opt = torch.optim.AdamW(
        params, lr=0.0015, betas=(0.9, 0.96), weight_decay=0.04, foreach=device != "mps"
    )
    q = torch.tensor([0.1, 0.5, 0.9], device=device)
    warm = min(200, max(10, steps // 12))
    sync(device)
    start = last = time.perf_counter()
    tfit = 0.0
    probes = 0
    active_steps = 0
    buf = []
    fingerprints = {}
    domain_streams = {}
    previous = None
    validation_scores = {}
    trajectory = []
    rates = {k: cfg.scale if branch else 0.0 for k in keys}
    print("start", folder.name, steps, flush=True)
    try:
        for step in range(1, steps + 1):
            factor = (
                step / warm
                if step <= warm
                else 0.08 + 0.92 * (1 + math.cos(math.pi * (step - warm) / (steps - warm))) / 2
            )
            for g in opt.param_groups:
                g["lr"] = 0.0015 * factor
            inputs, y = stream.get(sizes)
            if step in {1, 2000, 4000, steps}:
                fingerprints[str(step)] = minibatch_hash(inputs, y)
                # Save the actual per-domain supervision stream, not just its RNG seed.
                domain_streams[str(step)] = {
                    d: minibatch_hash({}, {d: arr}) for d, arr in y.items()
                }
            opt.zero_grad(set_to_none=True)
            probe = cfg.probing and step > cfg.burn and (step - cfg.burn - 1) % cfg.every == 0
            if probe:
                mat, norms = alignment(m, branch, previous, (inputs, y), q)
                rates, diagnostics = gate.update(mat)
                probes += 1
                append(
                    dict(
                        step=step, previous=step - 1, keys=keys, **diagnostics, **norms, rates=rates
                    ),
                    folder / "probes.jsonl",
                )
            if controls is not None:
                rates = controls[step - 1]
            if not trajectory or probe or rates != trajectory[-1]["rates"]:
                trajectory.append(dict(start=step, end=step, rates=rates.copy()))
            else:
                trajectory[-1]["end"] = step
            output = m(**inputs)
            primary = parts(output, y, q, True)
            main = supervised(primary)
            active = any(v > 0 for v in rates.values())
            if active:
                losses = branch.losses(inputs, y)
                extra = weighted(losses, rates)
                total = main + extra
                active_steps += 1
            else:
                if branch:
                    branch.state = None
                extra = main.detach() * 0.0
                total = main
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, foreach=False)
            if active:
                torch.nn.utils.clip_grad_norm_(branch.head.parameters(), 1.0, foreach=False)
            opt.step()
            if branch:
                update(branch.teacher, m)
            if gate:
                previous = (inputs, y)
            buf.append(torch.stack([main.detach(), extra.detach(), gn.detach()]))
            if step in (1, 50, 200, steps) or step % 500 == 0:
                sync(device)
                stop = time.perf_counter()
                tfit += stop - last
                a, b, c = torch.stack(buf).mean(0).cpu().tolist()
                if not math.isfinite(a + b + c):
                    raise FloatingPointError(step)
                if step == 1:
                    first_loss = a
                if monitor and (step % 500 == 0 or step == steps):
                    validation_scores = validation(m, pools[1], sizes, device, q)
                append(
                    dict(
                        step=step,
                        main=a,
                        extra=b,
                        gnorm=c,
                        ms=(stop - last) * 1e3 / len(buf),
                        validation=validation_scores
                        if monitor and (step % 500 == 0 or step == steps)
                        else {},
                        rates=rates,
                    ),
                    folder / "history.jsonl",
                )
                print(
                    folder.name,
                    step,
                    round(a, 5),
                    round(b, 5),
                    round((stop - last) * 1e3 / len(buf), 2),
                    "ms",
                    flush=True,
                )
                buf = []
                last = time.perf_counter()
    finally:
        if branch:
            branch.detach()
    sync(device)
    duration = time.perf_counter() - start
    for entry in trajectory:
        append(entry, folder / "rates.jsonl")
    extra = dict(
        settings=asdict(cfg),
        init=initial,
        minibatches=fingerprints,
        supervision=domain_streams,
        first_loss=first_loss,
        source=code,
        ema=EMA if branch else None,
        trace=sha(folder / "rates.jsonl"),
        probes=probes,
        probe_sha=sha(folder / "probes.jsonl") if probes else None,
        derived_from=ref,
        weights=summary(trajectory, keys, steps),
        active_steps=active_steps,
        online_positions=steps * sum(sizes.values()) * 64,
        probe_positions=probes * 2 * sum(sizes.values()) * 64,
        teacher_positions=(active_steps + probes) * sum(sizes.values()) * 48,
        head_parameters=sum(p.numel() for p in branch.head.parameters()) if branch else 0,
        auxiliary=checkpt(branch.teacher, branch.head, folder) if branch and keep_aux else None,
    )
    return save_model(
        m.eval(),
        folder,
        dict(
            seed=seed,
            domains=cfg.domains,
            steps=steps,
            batch=sizes,
            loss_weight={k: WEIGHT[k] for k in sizes},
            balanced=cfg.balance,
            device=device,
            torch=str(torch.__version__),
            numpy=str(np.__version__),
            platform=platform.machine(),
            initial_lr=0.0015,
            training_schedule="fixed endpoint; train probes only; no validation selection",
            data_manifest_sha256=digest,
            train_seconds=tfit,
            fit_and_validation_seconds=duration,
            validation=validation_scores,
            adaptive=extra,
        ),
    )
