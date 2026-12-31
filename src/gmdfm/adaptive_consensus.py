"""Choose the lower auxiliary weight from two gradient comparisons."""

from __future__ import annotations

import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .adaptive import Branch, Gate, row_grads, supervised, weighted
from .adaptive_train import append, dump, read, rows, source, summary
from .batches import BatchStream, build_pools
from .jepa import EMA, minibatch_hash, update
from .model import SharedDynamics, save_model, weight_id
from .sources import sha
from .train import WEIGHT, parts, sync, validation

POLICY = "consensus"
MEAN = "consensus_mean"


def comparisons(model, branch, auxiliary, now, earlier, quant):
    """Share the auxiliary derivative; compute two distinct supervised derivatives."""
    was = model.training
    model.eval()
    try:
        params = [model.blocks[-2].out.weight, model.blocks[-1].ff[2].weight]
        x, y = auxiliary
        model(**x)
        a = row_grads(branch.losses(x, y), branch.cfg.keys, params)
        values = []
        for data, labels in (now, earlier):
            losses = parts(model(**data), labels, quant, True)
            branch.state = None
            grad = row_grads(losses, branch.cfg.keys, params)
            values.append(
                F.normalize(a, dim=1, eps=1.0e-10) @ F.normalize(grad, dim=1, eps=1.0e-10).T
            )
        array = torch.stack(values).cpu().numpy()
        if not np.isfinite(array).all():
            raise FloatingPointError("bad probe")
        return array
    finally:
        model.train(was)
        branch.state = None


def decide(first, second, pair):
    r1, q1 = first.update(pair[0])
    r2, q2 = second.update(pair[1])
    r = {k: min(r1[k], r2[k]) for k in r1}
    return r, dict(
        cos=pair.tolist(), current=r1, earlier=r2, strength=[q1["strength"], q2["strength"]]
    )


def code():
    return {**source(), "adaptive_consensus": sha(Path(__file__))}


def mean_control(cfg, parent):
    path = Path(parent)
    upstream = read(path / "model.json")["adaptive"]
    if (
        upstream["settings"] != {**asdict(cfg), "policy": POLICY}
        or sha(path / "rates.jsonl") != upstream["trace"]
    ):
        raise ValueError("mismatched consensus timeline")
    steps = rows(path / "rates.jsonl")
    m = summary(steps, cfg.keys, cfg.steps)
    if m != upstream["weights"]:
        raise ValueError("timeline mismatch")
    return {k: v["mean"] for k, v in m.items()}, upstream["trace"]


def train(cfg, folder, cache="cache", device="cpu", parent=None, pools=None, monitor=True):
    if cfg.policy != "auto" or cfg.burn < 2:
        raise ValueError(
            "Consensus takes only the original gate settings, with at least two initial batches."
        )
    policy = MEAN if parent else POLICY
    settings = {**asdict(cfg), "policy": policy}
    folder = Path(folder)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    rates, ref = mean_control(cfg, parent) if parent else (dict.fromkeys(cfg.keys, cfg.scale), None)
    folder.mkdir(exist_ok=False, parents=True)
    digest = sha(Path(cache) / "manifest.json")
    version = code()
    dump(
        dict(settings=settings, cache=digest, source=version, derived_from=ref),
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
    branch = Branch(m, cfg)
    gates = (Gate(cfg), Gate(cfg)) if parent is None else None
    stream = BatchStream(pools[0], seed + 743, device, True)
    sizes = cfg.sizes
    keys = cfg.keys
    params = list(m.parameters()) + list(branch.head.parameters())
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
    previous = earlier = None
    validation_scores = {}
    trajectory = []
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
                domain_streams[str(step)] = {
                    d: minibatch_hash({}, {d: arr}) for d, arr in y.items()
                }
            opt.zero_grad(set_to_none=True)
            probe = gates is not None and step > cfg.burn and (step - cfg.burn - 1) % cfg.every == 0
            if probe:
                pair = comparisons(m, branch, previous, (inputs, y), earlier, q)
                rates, details = decide(*gates, pair)
                probes += 1
                signatures = [minibatch_hash(*v) for v in [earlier, previous, (inputs, y)]]
                append(
                    dict(
                        step=step,
                        order=[step - 2, step - 1, step],
                        keys=keys,
                        **details,
                        rates=rates,
                        batches=signatures,
                    ),
                    folder / "probes.jsonl",
                )
            if not trajectory or probe:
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
                branch.state = None
                extra = main.detach() * 0.0
                total = main
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, foreach=False)
            if active:
                torch.nn.utils.clip_grad_norm_(branch.head.parameters(), 1.0, foreach=False)
            opt.step()
            update(branch.teacher, m)
            if gates:
                earlier, previous = previous, (inputs, y)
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
                print(folder.name, step, round(a, 5), round(b, 5), round(c, 5), flush=True)
                buf = []
                last = time.perf_counter()
    finally:
        branch.detach()
    sync(device)
    duration = time.perf_counter() - start
    for entry in trajectory:
        append(entry, folder / "rates.jsonl")
    extra = dict(
        settings=settings,
        init=initial,
        minibatches=fingerprints,
        supervision=domain_streams,
        first_loss=first_loss,
        source=version,
        ema=EMA,
        trace=sha(folder / "rates.jsonl"),
        probes=probes,
        probe_sha=sha(folder / "probes.jsonl") if probes else None,
        derived_from=ref,
        weights=summary(trajectory, keys, steps),
        active_steps=active_steps,
        online_positions=steps * sum(sizes.values()) * 64,
        probe_positions=probes * 3 * sum(sizes.values()) * 64,
        teacher_positions=(active_steps + probes) * sum(sizes.values()) * 48,
        head_parameters=sum(p.numel() for p in branch.head.parameters()),
        auxiliary=None,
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
            training_schedule="two supervision batches; exploratory; train-only feedback",
            data_manifest_sha256=digest,
            train_seconds=tfit,
            fit_and_validation_seconds=duration,
            validation=validation_scores,
            adaptive=extra,
        ),
    )
