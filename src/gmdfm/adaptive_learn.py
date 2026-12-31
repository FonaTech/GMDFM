"""Exploratory 30-parameter online controller. Runs only at training time.

Each probe emits one action for each domain using the current 10 features.
The current shadow losses never enter the logits for that decision. The training
signal for the next decision comes from alternative one-step AdamW updates of
two shared matrices, leaving the real model and all optimizer buffers intact.
"""

from __future__ import annotations

import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .adaptive import ORDER, Branch, row_grads, supervised, weighted
from .adaptive_train import append, dump, read, sha, source, summary
from .batches import BatchStream, build_pools
from .jepa import EMA, minibatch_hash, update
from .model import SharedDynamics, save_model, weight_id
from .train import WEIGHT, parts, sync, validation

ACTIONS = np.array([0.0, 0.12, 0.24])
LAYERS = ("blocks.2.out.weight", "blocks.3.ff.2.weight")


def softmax(x):
    q = np.exp(x - x.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


class Controller:
    def __init__(self, cfg):
        self.cfg = cfg
        self.W = np.zeros((10, 3), dtype=np.float64)
        self.recent = np.zeros(len(cfg.keys))
        self.age = 0

    def features(self, step, cos, aux, task):
        n = len(self.cfg.keys)
        cos = np.asarray(cos, dtype=float)
        if cos.shape != (n, n) or (abs(cos) > 1.001).any():
            raise ValueError("bad cosine")
        diagonal = cos.diagonal()
        other = (cos.sum(1) - diagonal) / max(1, n - 1)
        ids = np.eye(4)[[ORDER.index(k) for k in self.cfg.keys]]
        rel = np.log((np.asarray(aux) + 1.0e-7) / (np.asarray(task) + 1.0e-7))
        x = np.column_stack(
            [
                np.ones(n),
                ids,
                np.full(n, 2 * step / self.cfg.steps - 1),
                np.tanh(diagonal / 0.10),
                np.tanh(other / 0.04),
                np.tanh(rel / 3),
                self.recent,
            ]
        )
        if x.shape != (n, 10) or not np.isfinite(x).all():
            raise ValueError("bad inputs")
        return x

    def choose(self, x):
        prob = softmax(x @ self.W)
        choice = prob.argmax(1)
        return dict(zip(self.cfg.keys, ACTIONS[choice].tolist())), prob

    def learn(self, x, shadow):
        n = len(self.cfg.keys)
        s = np.asarray(shadow, dtype=float)
        if s.shape != (1 + 2 * n, n) or (s <= 0).any() or not np.isfinite(s).all():
            raise FloatingPointError("invalid virtual losses")
        gains = np.log(s[0] / s[1:].reshape(n, 2, n))
        own = gains[np.arange(n), :, np.arange(n)]
        others = (gains.sum(2) - own) / max(1, n - 1)
        util = (1 - self.cfg.cross_weight) * own + self.cfg.cross_weight * others
        reward = np.column_stack([np.zeros(n), util])
        norm = reward / (abs(reward).max(1, keepdims=True) + 1.0e-5)
        target = softmax(2 * norm)
        probs = softmax(x @ self.W)
        self.W = 0.99 * self.W + 0.35 * (x.T @ (target - probs)) / n
        self.recent = 0.75 * self.recent + 0.25 * norm[:, 2]
        self.age += 1
        return reward, target


@torch.no_grad()
def virtual_step(weights, opt, raw):
    """AdamW proposal for the selected matrices, with local norm clipping."""
    if len(opt.param_groups) != 1:
        raise ValueError("Expected one parameter group")
    group = opt.param_groups[0]
    lr = group["lr"]
    beta1, beta2 = group["betas"]
    g = raw * torch.clamp(1.0 / (raw.norm() + 1.0e-6), max=1.0)
    i = 0
    new = {}
    for name, p in weights.items():
        state = opt.state.get(p)
        if not state:
            raise ValueError("Uninitialised moments")
        step = int(state["step"].item()) + 1
        grad = g[i : i + p.numel()].reshape_as(p)
        mean = state["exp_avg"] * beta1 + (1.0 - beta1) * grad
        var = state["exp_avg_sq"] * beta2 + (1.0 - beta2) * grad.square()
        norm = var.sqrt() / math.sqrt(1.0 - beta2**step) + group["eps"]
        new[name] = (1.0 - lr * group["weight_decay"]) * p - (
            lr / (1.0 - beta1**step)
        ) * mean / norm
        i += p.numel()
    if i != raw.numel():
        raise ValueError("wrong proposal dimension")
    return new


def probe(model, branch, optimizer, ctl, previous, current, q, step):
    cfg = ctl.cfg
    keys = cfg.keys
    live = dict(model.named_parameters())
    weights = {k: live[k] for k in LAYERS}
    params = list(weights.values())
    mode = model.training
    model.eval()
    try:
        x, y = previous
        primary = parts(model(**x), y, q, True)
        auxiliary = branch.losses(x, y)
        main = torch.cat(
            [
                u.detach().flatten()
                for u in torch.autograd.grad(supervised(primary), params, retain_graph=True)
            ]
        )
        aux = row_grads(auxiliary, keys, params)
        a, b = current
        task = row_grads(parts(model(**a), b, q, True), keys, params)
        branch.state = None
        similarity = F.normalize(aux, dim=1, eps=1.0e-10) @ F.normalize(task, dim=1, eps=1.0e-10).T
        context = (
            torch.cat([similarity, aux.norm(dim=1)[None], task.norm(dim=1)[None]], dim=0)
            .cpu()
            .numpy()
        )
        feats = ctl.features(step, context[:-2], context[-2], context[-1])
        # Emit the decision before computing this round's counterfactual outcomes.
        rates, predicted = ctl.choose(feats)

        def measure(gradient):
            proposed = virtual_step(weights, optimizer, gradient)
            with torch.no_grad():
                out = torch.func.functional_call(model, proposed, (), kwargs=a, strict=False)
                task_values = parts(out, b, q, True)
                return torch.stack([task_values[d] for d in keys])

        losses = [measure(main)]
        denom = sum(WEIGHT[d] for d in keys)
        for i, d in enumerate(keys):
            for action in ACTIONS[1:]:
                losses.append(measure(main + float(action * WEIGHT[d] / denom) * aux[i]))
        shadow = torch.stack(losses).cpu().numpy().astype(float)
        rewards, target = ctl.learn(feats, shadow)
        return rates, dict(
            step=step,
            keys=keys,
            context=context.tolist(),
            features=feats.tolist(),
            selected=rates,
            prob=predicted.tolist(),
            shadow=shadow.tolist(),
            rewards=rewards.tolist(),
            target=target.tolist(),
            after=ctl.W.tolist(),
        )
    finally:
        branch.state = None
        model.train(mode)


def learned_source():
    return {**source(), "adaptive_learn": sha(Path(__file__))}


def train(cfg, dest, device="cpu", cache="cache", pools=None, mean_of=None, monitor=True):
    if (
        cfg.policy != "auto"
        or cfg.balance
        or cfg.burn < 1
        or cfg.scale != 0.12
        or cfg.ceiling != 0.24
    ):
        raise ValueError("Expected adaptive initialisation with the predeclared actions")
    label = "learned" if mean_of is None else "learned_mean"
    seed = cfg.seed
    steps = cfg.steps
    sizes = cfg.sizes
    settings = {**asdict(cfg), "policy": label}
    rates = {d: cfg.scale for d in cfg.keys}
    parent = None
    if mean_of is not None:
        mean_of = Path(mean_of)
        origin = read(mean_of / "model.json")["adaptive"]
        parent = sha(mean_of / "rates.jsonl")
        if (
            origin["trace"] != parent
            or origin["settings"] != {**settings, "policy": "learned"}
            or origin["source"] != learned_source()
        ):
            raise ValueError("Wrong learned parent")
        rates = {k: origin["weights"][k]["mean"] for k in cfg.keys}
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    digest = sha(Path(cache) / "manifest.json")
    sources = learned_source()
    dump(
        dict(settings=settings, cache=digest, source=sources, derived_from=parent),
        dest / "recipe.json",
    )
    if pools is None:
        pools = (
            build_pools(cache, "train", cfg.domains),
            build_pools(cache, "val", cfg.domains) if monitor else None,
        )
    torch.manual_seed(seed)
    m = SharedDynamics().to(device)
    initial = weight_id(m)
    branch = Branch(m, cfg)
    controller = Controller(cfg) if mean_of is None else None
    batches = BatchStream(pools[0], seed + 743, device, True)
    opt = torch.optim.AdamW(
        [*m.parameters(), *branch.head.parameters()],
        lr=0.0015,
        betas=(0.9, 0.96),
        weight_decay=0.04,
        foreach=device != "mps",
    )
    q = torch.tensor([0.1, 0.5, 0.9], device=device)
    warm = min(200, max(10, steps // 12))
    sync(device)
    start = last = time.perf_counter()
    tfit = 0.0
    probes = active_steps = 0
    buf = []
    fingerprints = {}
    targets = {}
    previous = None
    valid = {}
    trace = []
    print("start", dest.name, steps, flush=True)
    try:
        for step in range(1, steps + 1):
            factor = (
                step / warm
                if step <= warm
                else 0.08 + 0.92 * (1 + math.cos(math.pi * (step - warm) / (steps - warm))) / 2
            )
            for g in opt.param_groups:
                g["lr"] = 0.0015 * factor
            inp, y = batches.get(sizes)
            if step in {1, 2000, 4000, steps}:
                fingerprints[str(step)] = minibatch_hash(inp, y)
                targets[str(step)] = {d: minibatch_hash({}, {d: v}) for d, v in y.items()}
            opt.zero_grad(set_to_none=True)
            tick = (
                controller is not None
                and step > cfg.burn
                and (step - cfg.burn - 1) % cfg.every == 0
            )
            if tick:
                rates, entry = probe(m, branch, opt, controller, previous, (inp, y), q, step)
                probes += 1
                append(entry, dest / "probes.jsonl")
            if not trace or tick:
                trace.append(dict(start=step, end=step, rates=rates.copy()))
            else:
                trace[-1]["end"] = step
            primary = supervised(parts(m(**inp), y, q, True))
            on = any(w > 0 for w in rates.values())
            if on:
                extra = weighted(branch.losses(inp, y), rates)
                loss = primary + extra
                active_steps += 1
            else:
                branch.state = None
                extra = primary.detach() * 0.0
                loss = primary
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, foreach=False)
            if on:
                torch.nn.utils.clip_grad_norm_(branch.head.parameters(), 1.0, foreach=False)
            opt.step()
            update(branch.teacher, m)
            previous = (inp, y)
            buf.append(torch.stack([primary.detach(), extra.detach(), gn.detach()]))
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
                    valid = validation(m, pools[1], sizes, device, q)
                append(
                    dict(
                        step=step,
                        main=a,
                        extra=b,
                        gnorm=c,
                        ms=(stop - last) * 1.0e3 / len(buf),
                        validation=valid if monitor and (step % 500 == 0 or step == steps) else {},
                        rates=rates,
                    ),
                    dest / "history.jsonl",
                )
                print(
                    dest.name,
                    step,
                    round(a, 5),
                    round(b, 5),
                    round((stop - last) * 1.0e3 / len(buf), 2),
                    "ms",
                    flush=True,
                )
                buf = []
                last = time.perf_counter()
    finally:
        branch.detach()
    sync(device)
    duration = time.perf_counter() - start
    for record in trace:
        append(record, dest / "rates.jsonl")
    extra = dict(
        settings=settings,
        init=initial,
        minibatches=fingerprints,
        supervision=targets,
        first_loss=first_loss,
        source=sources,
        ema=EMA,
        trace=sha(dest / "rates.jsonl"),
        probes=probes,
        probe_sha=sha(dest / "probes.jsonl") if probes else None,
        derived_from=parent,
        weights=summary(trace, cfg.keys, steps),
        active_steps=active_steps,
        online_positions=steps * sum(sizes.values()) * 64,
        probe_positions=probes * 2 * sum(sizes.values()) * 64,
        shadow_positions=(1 + 2 * len(cfg.keys)) * probes * sum(sizes.values()) * 64,
        teacher_positions=(active_steps + probes) * sum(sizes.values()) * 48,
        head_parameters=sum(p.numel() for p in branch.head.parameters()),
        controller_parameters=controller.W.tolist() if controller else None,
        auxiliary=None,
    )
    return save_model(
        m.eval(),
        dest,
        dict(
            seed=seed,
            domains=cfg.domains,
            steps=steps,
            batch=sizes,
            loss_weight={k: WEIGHT[k] for k in sizes},
            balanced=False,
            device=device,
            torch=str(torch.__version__),
            numpy=str(np.__version__),
            platform=platform.machine(),
            initial_lr=0.0015,
            training_schedule="training shadow probes, no validation selection",
            data_manifest_sha256=digest,
            train_seconds=tfit,
            fit_and_validation_seconds=duration,
            validation=valid,
            adaptive=extra,
        ),
    )
