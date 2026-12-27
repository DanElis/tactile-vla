"""Обучение одной копии медленной ветки."""
import json
import time
from pathlib import Path

import torch

from . import config
from .losses import loss_touch
from .metrics import coverage, nll
from .model.slow import SlowModel
from .sim.dataset import Norm, make_split
from .types import Sample


@torch.no_grad()
def predict(model, sample, batch=2048):
    """Прогноз для всей выборки; ответ всегда на процессоре."""
    model.eval()
    dev = next(model.parameters()).device
    outs = [model(sample[slice(a, a + batch)].map(lambda x: x.to(dev))).map(lambda x: x.cpu())
            for a in range(0, len(sample), batch)]
    cls = type(outs[0])
    return cls(**{k: torch.cat([getattr(o, k) for o in outs]) for k in outs[0].__dict__})


def train(cfg, seed, out_dir, device="cpu", log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save(cfg, out_dir / "config.yaml")
    torch.manual_seed(seed)
    t, tc = time.time(), cfg["train"]
    tr, va = make_split(cfg, "train", seed), make_split(cfg, "val", seed)
    data = Sample.cat([tr.pre, tr.post])
    norm = Norm.fit(data)
    data, val = norm.apply(data), norm.apply(Sample.cat([va.pre, va.post]))
    log(f"устройство {device}, данные: {len(data)} окон, std = {[round(x, 3) for x in norm.std.tolist()]}, {time.time() - t:.0f} с")

    model = SlowModel(cfg)
    full = data.fut_mask.all(1)
    model.init_peaks(data.future[full])
    model.to(device)
    data = data.map(lambda x: x.to(device))
    params = [p for n, p in model.named_parameters() if not n.startswith(("head_base", "head_gain"))]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = len(data) // tc["batch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=steps * tc["epochs"], pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)
    tau, history, best = cfg["loss"]["tau"], [], float("inf")
    for epoch in range(tc["epochs"]):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(data), generator=gen)[:steps * tc["batch"]].view(steps, -1):
            b = data[idx.to(device)]
            o = model(b)
            loss = loss_touch(b.future, b.fut_mask, o.logp, o.center, o.width, tau)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
            opt.step()
            sched.step()
            total += loss.item()
        o = predict(model, val)
        with torch.no_grad():
            vloss = loss_touch(val.future, val.fut_mask, o.logp, o.center, o.width, tau).item()
        history.append(dict(epoch=epoch, train=total / steps, val=vloss, val_nll=nll(val, o)))
        if vloss < best:                                     # берём лучшую эпоху по валидации
            best, keep = vloss, epoch
            torch.save(dict(model=model.state_dict(), std=norm.std, cfg=cfg, seed=seed, epoch=epoch),
                       out_dir / "model.pt")
        if epoch % 5 == 4 or epoch == 0:
            log(f"эпоха {epoch + 1}: train {total / steps:.2f}, val {vloss:.2f}, {time.time() - t:.0f} с")
    model, norm, _ = load(out_dir)
    o = predict(model, val)
    cov = {str(q): v[0] for q, v in coverage(val, o).items()}
    res = dict(seed=seed, best_epoch=keep, seconds=time.time() - t, val_nll=nll(val, o), val_coverage=cov,
               history=history)
    (out_dir / "train.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"готово: лучшая эпоха {keep + 1}, val NLL {res['val_nll']:.3f}, доли {cov}")
    return res


def load(out_dir):
    ck = torch.load(Path(out_dir) / "model.pt", weights_only=True, map_location="cpu")
    model = SlowModel(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, Norm(ck["std"]), ck["cfg"]
