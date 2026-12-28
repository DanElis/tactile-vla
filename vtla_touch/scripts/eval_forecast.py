"""Проверка прогнозов этапа 1 на новых предметах.

python scripts/eval_forecast.py --runs DIR/stage1 --out DIR  # тест, 5 seed, критерии, графики
python scripts/eval_forecast.py --tau DIR                    # выбрать tau по честности на валидации -> DIR/tau.json
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vtla_touch import metrics as M  # noqa: E402
from vtla_touch.sim.dataset import kind_mask, load_true, make_split  # noqa: E402
from vtla_touch.sim.world import weight  # noqa: E402
from vtla_touch.trainer import load, predict  # noqa: E402
from vtla_touch.types import CHANNELS, LOAD  # noqa: E402

KINDS = ["clear", "opaque_binary", "opaque_any", "noisy", "rare", "unseen"]
TAIL = 5   # «установившаяся» нагрузка — среднее по последним 5 моментам прогноза


def load_peaks(cfg, norm, o):
    """Слитые пики по LOAD в ньютонах."""
    e, std = cfg["eval"], norm.std[LOAD]
    return M.merge_peaks(o.logp, o.center[..., LOAD] * std, o.width[..., LOAD] * std, e["merge_sep"], e["dust_prob"])


def future_times(cfg, split, rows):
    return split.t_pre[rows][:, None] + cfg["dims"]["DT"] * np.arange(1, cfg["dims"]["H"] + 1)


def check_binary(cfg, split, rows, pk):
    """Два пика, их вероятности и расстояние центров до настоящих нагрузок пустой и полной."""
    e, c = cfg["eval"], cfg["criteria_stage1"]
    ep, t = split.ep.take(rows), future_times(cfg, split, rows)
    truth = np.stack([load_true(ep, weight(cfg, ep.obj, np.full(len(ep), lv))[:, None], t)[:, -TAIL:].mean(1)
                      for lv in (0.0, 1.0)], 1)
    n_main = (pk.prob > e["main_peak_prob"]).sum(1).numpy()
    top = pk.prob.topk(2, dim=1)
    ctr = pk.center[..., -TAIL:].mean(-1).gather(1, top.indices).numpy()
    prob = top.values.numpy()
    order = ctr.argsort(1)
    ctr, prob = np.take_along_axis(ctr, order, 1), np.take_along_axis(prob, order, 1)
    two = n_main == 2
    err = np.abs(ctr - truth) / truth
    lo, hi = c["binary_prob"]
    return dict(two_peaks=two.mean(), prob_empty=prob[two, 0].mean(), prob_full=prob[two, 1].mean(),
                prob_ok=((prob > lo) & (prob < hi)).all(1)[two].mean(),
                err_empty=err[two, 0].mean(), err_full=err[two, 1].mean(),
                err_ok=(err < c["binary_center_err"]).all(1)[two].mean())


def check_clear(cfg, pk):
    top = pk.prob.max(1).values
    return dict(one_peak=(top > cfg["criteria_stage1"]["clear_prob"]).float().mean().item(), prob=top.mean().item())


def check_any(cfg, split, rows, norm, o, pk):
    """Разброс нагрузки в конце прогноза против настоящего и поиск двух острых ложных пиков."""
    e, rng = cfg["eval"], np.random.default_rng(0)
    ep, t = split.ep.take(rows), future_times(cfg, split, rows)[:, -1:]
    levels = rng.uniform(0, 1, (len(ep), e["n_mc"]))
    W = np.stack([weight(cfg, ep.obj, levels[:, j]) for j in range(e["n_mc"])], 1)
    true = load_true(ep, W, t) + rng.normal(0, cfg["sim"]["sensor_noise"][LOAD], W.shape)
    c, w = o.center[:, :, -1, LOAD] * norm.std[LOAD], o.width[:, :, -1, LOAD] * norm.std[LOAD]
    _, var = M.mix_moments(o.logp, c, w)
    ts, ps = true.std(1), var.sqrt().numpy()
    top = pk.prob.topk(2, dim=1)
    pw = pk.width[..., -1].gather(1, top.indices).numpy()
    sharp = (top.values.sum(1).numpy() > e["sharp_mass"]) & (pw < e["sharp_ratio"] * ts[:, None]).all(1)
    # расстояние Колмогорова между прогнозом и настоящим распределением
    q = np.sort(true, 1)
    cdf = np.stack([M.mix_cdf(torch.as_tensor(q[:, j], dtype=torch.float32), o.logp, c, w).numpy()
                    for j in range(q.shape[1])], 1)
    ks = np.abs(cdf - (np.arange(q.shape[1]) + 0.5) / q.shape[1]).max(1)
    ratio = ps / ts
    return dict(spread_err=np.abs(ratio - 1).mean(), spread_ratio=ratio.mean(),
                spread_ok=(np.abs(ratio - 1) < cfg["criteria_stage1"]["any_spread_err"]).mean(),
                sharp_pairs=sharp.mean(), ks=ks.mean())


def cov_table(s, o):
    res = {}
    for k in KINDS:
        m = kind_mask(s, k)
        if m.any():
            cov = M.coverage(s[m], o[m])
            res[k] = dict(c50=cov[0.5][0], c80=cov[0.8][0], c90=cov[0.9][0],
                          c90_by_channel=cov[0.9][1], nll=M.nll(s[m], o[m]))
    return res


def evaluate(run, split):
    model, norm, cfg = load(run)
    pre, post = norm.apply(split.pre), norm.apply(split.post)
    o, op = predict(model, pre), predict(model, post)
    res = dict(pre=cov_table(pre, o), post=cov_table(post, op))
    seen = ~kind_mask(pre, "unseen")
    res["nll_pre"], res["nll_post"] = M.nll(pre[seen], o[seen]), M.nll(post[seen], op[seen])
    pk = load_peaks(cfg, norm, o)
    if cfg["dims"]["K"] == 1:                                # один пик: сравниваем только честность и NLL
        return json.loads(json.dumps(res, default=float)), (cfg, norm, o, pk)
    rows = {k: kind_mask(pre, k) for k in KINDS}
    sub = lambda k: (rows[k].numpy().nonzero()[0], pk_take(pk, rows[k]))
    r, p = sub("opaque_binary")
    res["binary"] = check_binary(cfg, split, r, p)
    res["clear"] = check_clear(cfg, sub("clear")[1])
    r, p = sub("opaque_any")
    res["any"] = check_any(cfg, split, r, norm, o[rows["opaque_any"]], p)
    res["raw_main_peaks"] = {k: (o.logp[rows[k]].exp() > cfg["eval"]["main_peak_prob"]).sum(1).float().mean().item()
                             for k in KINDS}
    return json.loads(json.dumps(res, default=float)), (cfg, norm, o, pk)


def pk_take(pk, m):
    return M.Peaks(pk.prob[m], pk.center[m], pk.width[m])


def agg(items, path):
    v = []
    for r in items:
        for p in path:
            r = r[p]
        v.append(r)
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def criteria(cfg, mix, one):
    """Список (что проверяем, среднее, разброс, выполнено)."""
    c, share, out = cfg["criteria_stage1"], cfg["eval"]["scene_share"], []

    def add(name, items, path, ok):
        m, s = agg(items, path)
        out.append(dict(name=name, mean=m, std=s, ok=bool(ok(m))))

    lo, hi = c["binary_prob"]
    add("opaque_binary: доля сцен ровно с двумя пиками", mix, ["binary", "two_peaks"], lambda v: v >= share)
    add("opaque_binary: вероятность пика «пустая»", mix, ["binary", "prob_empty"], lambda v: lo <= v <= hi)
    add("opaque_binary: вероятность пика «полная»", mix, ["binary", "prob_full"], lambda v: lo <= v <= hi)
    add("opaque_binary: доля сцен, где обе вероятности 0.4–0.6", mix, ["binary", "prob_ok"], lambda v: v >= share)
    add("opaque_binary: ошибка центра «пустая»", mix, ["binary", "err_empty"], lambda v: v <= c["binary_center_err"])
    add("opaque_binary: ошибка центра «полная»", mix, ["binary", "err_full"], lambda v: v <= c["binary_center_err"])
    add("clear: доля сцен с одним пиком > 0.9", mix, ["clear", "one_peak"], lambda v: v >= share)
    add("opaque_any: ошибка разброса", mix, ["any", "spread_err"], lambda v: v <= c["any_spread_err"])
    add("opaque_any: доля сцен с двумя острыми ложными пиками", mix, ["any", "sharp_pairs"], lambda v: v <= 1 - share)
    a, b = c["coverage90"]
    for k in KINDS[:-1]:
        add(f"{k}: доля GT в интервале 90%", mix, ["pre", k, "c90"], lambda v: a <= v <= b)
    diff = [m["nll_pre"] - o["nll_pre"] for m, o in zip(mix, one)]
    out.append(dict(name="NLL: K=6 минус K=1 (меньше нуля — лучше)", mean=float(np.mean(diff)),
                    std=float(np.std(diff, ddof=1)), ok=bool(np.mean(diff) < -np.std(diff, ddof=1))))
    return out


# ---------- графики ----------
INK, GREY, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TITLES = {"clear": "clear: уровень виден", "opaque_binary": "opaque_binary: пустая или полная",
          "opaque_any": "opaque_any: любой уровень", "noisy": "noisy: дрожащий датчик",
          "rare": "rare: мало примеров", "unseen": "unseen: такого не было"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=GREY, labelsize=8, length=0)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def quantiles(o, i, std, levels):
    """Квантили смеси LOAD по моментам, Н: численно, по сетке."""
    c, w, p = o.center[i, :, :, LOAD] * std, o.width[i, :, :, LOAD] * std, o.logp[i].exp()
    grid = torch.linspace(-1, 8, 900)
    cdf = (p[:, None, None] * torch.special.ndtr((grid - c[..., None]) / w[..., None])).sum(0)
    return [grid[(cdf < q).sum(-1).clamp(max=899)].numpy() for q in levels]


def fig_forecasts(path, split, state):
    """Прогнозы нагрузки: по одной сцене каждого типа, в которой план достаточно быстрый."""
    cfg, norm, o, pk = state
    t = cfg["dims"]["DT"] * np.arange(1, cfg["dims"]["H"] + 1) * 1000
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, k in zip(axes.flat, KINDS):
        rows = kind_mask(split.pre, k).numpy().nonzero()[0]
        rows = rows[(split.ep.rate[rows] > 20) & (split.ep.rate[rows] < 30)]
        i = rows[0]                                          # первая подходящая, не лучшая
        q05, q95 = quantiles(o, i, norm.std[LOAD], (0.05, 0.95))
        ax.fill_between(t, q05, q95, color=BLUE, alpha=0.12, lw=0)
        for j in pk.prob[i].argsort(descending=True):
            p = pk.prob[i, j].item()
            if p > cfg["eval"]["main_peak_prob"]:
                y = pk.center[i, j].numpy()
                ax.plot(t, y, color=BLUE, lw=2, solid_capstyle="round")
                ax.annotate(f"{p:.2f}", (t[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                            fontsize=8, color=INK, va="center")
        ax.plot(t, split.pre.future[i, :, LOAD], ".", color=ORANGE, ms=5)
        ax.set_title(TITLES[k], fontsize=9, color=INK, loc="left")
        ax.set_ylim(-0.6, 7)
        ax.set_xlim(0, 545)
        style(ax)
    axes[1, 1].set_xlabel("время от t0, мс", color=GREY, fontsize=9)
    fig.supylabel("LOAD, Н", color=GREY, fontsize=9)
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.12),
         plt.Line2D([], [], color=ORANGE, marker=".", ls="", ms=8)]
    fig.legend(h, ["центр пика и его вероятность", "интервал 90%", "что записал датчик"], loc="upper right",
               ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Прогноз нагрузки до контакта, новые предметы", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def fig_calibration(path, cfg, mix, one):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    a, b = cfg["criteria_stage1"]["coverage90"]
    for ax, w, title in zip(axes, ("pre", "post"), ("до касания (t_pre)", "после касания (t_post)")):
        ax.axhspan(a, b, color=GRID, alpha=0.6, lw=0)
        ax.axhline(0.9, color=GREY, lw=1)
        for items, col, dx, name in ((mix, BLUE, -0.12, "K = 6"), (one, ORANGE, 0.12, "K = 1")):
            ms = [agg(items, [w, k, "c90"]) for k in KINDS]
            ax.errorbar(np.arange(len(KINDS)) + dx, [m for m, _ in ms], [s for _, s in ms], fmt="o", color=col,
                        ms=7, lw=1.5, label=name)
        ax.set_xticks(range(len(KINDS)), KINDS, rotation=25)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("доля GT в интервале 90%", color=GREY, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, help="папка с запусками K*_s*")
    p.add_argument("--out", type=Path, help="куда писать forecast.json и графики")
    p.add_argument("--tau", type=Path, help="папка прогона, в которой лежит tau/")
    a = p.parse_args()
    if a.tau:
        split, scores = None, {}
        for run in sorted((a.tau / "tau").glob("*/train.json")):
            run = run.parent
            model, norm, cfg = load(run)
            seed = json.loads((Path(run) / "train.json").read_text(encoding="utf-8"))["seed"]
            split = split or make_split(cfg, "val", seed)
            line = []
            for s in (split.pre, split.post):
                s = norm.apply(s)
                line.append(cov_table(s, predict(model, s)))
            dev = np.mean([abs(r[k][c] - q) for r in line for k in r for c, q in (("c50", .5), ("c80", .8), ("c90", .9))])
            if run.name.isdigit():
                scores[int(run.name)] = float(dev)
            print(f"tau {run.name:7s} отклонение от честности {dev:.4f} | "
                  + " | ".join(f"{k} c90 {line[0][k]['c90']:.3f}/{line[1][k]['c90']:.3f} nll {line[0][k]['nll']:+.2f}"
                               for k in line[0]))
        best = min(scores, key=scores.get)
        (a.tau / "tau.json").write_text(json.dumps(dict(tau=best, scores=scores), indent=1), encoding="utf-8")
        print(f"выбран tau = {best}")
        return
    runs = sorted(a.runs.glob("K*_s*"))
    print("запуски:", " ".join(r.name for r in runs))
    cfg = load(runs[0])[2]
    split = make_split(cfg, "test", cfg["dataset"]["test_seed"])
    res, state = {}, None
    for r in runs:
        res[r.name], st = evaluate(r, split)
        if r.name == "K6_s0":
            state = st
    mix = [v for k, v in res.items() if k.startswith("K6")]
    one = [v for k, v in res.items() if k.startswith("K1")]
    table = criteria(cfg, mix, one)
    for row in table:
        print(f"{'да ' if row['ok'] else 'НЕТ'} {row['mean']:+.3f} ± {row['std']:.3f}  {row['name']}")
    print("\nтип            | c50 / c80 / c90 до касания | c90 после | NLL K6 / K1 до | после | пиков без слияния")
    for k in KINDS:
        g = lambda items, *path: agg(items, path)[0]
        print(f"{k:14s} | {g(mix, 'pre', k, 'c50'):.3f} {g(mix, 'pre', k, 'c80'):.3f} {g(mix, 'pre', k, 'c90'):.3f} "
              f"| {g(mix, 'post', k, 'c90'):.3f} | {g(mix, 'pre', k, 'nll'):+.3f} / {g(one, 'pre', k, 'nll'):+.3f} "
              f"| {g(mix, 'post', k, 'nll'):+.3f} / {g(one, 'post', k, 'nll'):+.3f} | {g(mix, 'raw_main_peaks', k):.1f}"
              f" | c90 по величинам " + " ".join(
                  f"{CHANNELS[d][0]}{np.mean([m['pre'][k]['c90_by_channel'][d] for m in mix]):.2f}" for d in range(4)))
    print("\nпрочее:", json.dumps({f"{a}.{b}": [round(x, 3) for x in agg(mix, [a, b])]
                                   for a in ("binary", "clear", "any") for b in mix[0][a]}, ensure_ascii=False))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "forecast.json").write_text(json.dumps(dict(criteria=table, runs=res), ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    fig_forecasts(a.out / "forecasts.png", split, state)
    fig_calibration(a.out / "calibration.png", cfg, mix, one)


if __name__ == "__main__":
    main()
