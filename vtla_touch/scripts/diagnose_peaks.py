"""Почему у clear больше одного пика, а у opaque_binary больше двух. Без обучения, по готовым весам.

python scripts/diagnose_peaks.py --runs DIR/stage1
Критерии этапа не меняет: только показывает, что это за лишние пики."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_forecast import TAIL, load, load_peaks, make_split, predict  # noqa: E402
from vtla_touch import metrics as M  # noqa: E402
from vtla_touch.sim.dataset import kind_mask  # noqa: E402
from vtla_touch.types import LOAD  # noqa: E402


def med(x, f="{:.2f}"):
    x = np.asarray(x, float)
    return "-" if len(x) == 0 else "/".join(f.format(v) for v in np.percentile(x, [10, 50, 90]))


def report_clear(cfg, split, o, std, pk, rows):
    lim = cfg["criteria_stage1"]["clear_prob"]
    prob, ctr, wid = (x[rows].numpy() for x in (pk.prob, pk.center, pk.width))
    W = split.ep.W[rows]
    order = (-prob).argsort(1)
    r = np.arange(len(W))
    a, b = order[:, 0], order[:, 1]
    bad = prob[r, a] <= lim
    diff = np.abs(ctr[r, a] - ctr[r, b])                                  # [n, H], Н
    tail = diff[:, -TAIL:].mean(1)
    print(f"  clear: не прошло {bad.mean():.3f} сцен. Среди них (10/50/90%):")
    print(f"    вероятности двух главных пиков: {med(prob[r, a][bad])} и {med(prob[r, b][bad])}")
    print(f"    расстояние между ними в конце прогноза: {med(tail[bad])} Н = {med(100 * (tail / W)[bad], '{:.0f}')} % веса")
    print(f"    наибольшее расстояние: {med(diff.max(1)[bad])} Н, в момент {med((diff.argmax(1)[bad] + 1) * cfg['dims']['DT'] * 1000, '{:.0f}')} мс")
    print(f"    ширина главного пика в конце: {med(wid[r, a, -1][bad], '{:.3f}')} Н (у прошедших {med(wid[r, a, -1][~bad], '{:.3f}')})")
    third = np.digitize(W, np.quantile(W, [1 / 3, 2 / 3]))
    print("    не прошло по весу (лёгкие, средние, тяжёлые): " + ", ".join(f"{bad[third == i].mean():.2f}" for i in range(3)))
    m = np.zeros(len(split.ep), bool)
    m[rows] = True
    c, w = o.center[m][..., LOAD] * std, o.width[m][..., LOAD] * std
    shares = []
    for sep in (2, 3, 4, 6):
        p = M.merge_peaks(o.logp[m], c, w, sep, cfg["eval"]["dust_prob"]).prob.max(1).values
        shares.append(f"{sep} сигм: {(p > lim).float().mean():.3f}")
    # доля вероятности не дальше 10% веса от главного пика
    near = (np.abs(ctr[:, :, -TAIL:].mean(2) - ctr[r, a, -TAIL:].mean(1)[:, None]) < 0.1 * W[:, None])
    shares.append(f"в пределах 10% веса от главного: {((prob * near).sum(1) > lim).mean():.3f}")
    print("    для сведения, доля сцен с одним пиком при слиянии ближе чем " + ", ".join(shares))


def report_binary(cfg, split, pk, rows):
    prob, ctr = pk.prob[rows].numpy(), pk.center[rows][..., -TAIL:].mean(-1).numpy()
    n = (prob > cfg["eval"]["main_peak_prob"]).sum(1)
    dist, extra = [], []
    for p, c in zip(prob[n > 2], ctr[n > 2]):
        order = (-p).argsort()
        for j in order[2:]:
            if p[j] > cfg["eval"]["main_peak_prob"]:
                near = c[order[:2]][np.abs(c[order[:2]] - c[j]).argmin()]
                dist.append(100 * abs(c[j] - near) / near)
                extra.append(p[j])
    print(f"  opaque_binary: пиков 1 / 2 / 3 / больше: {np.mean(n == 1):.2f} / {np.mean(n == 2):.2f} / "
          f"{np.mean(n == 3):.2f} / {np.mean(n > 3):.2f}")
    print(f"    лишний пик: вероятность {med(extra)}, до ближайшего главного {med(dist, '{:.0f}')} % его нагрузки")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    runs = sorted(p.parse_args().runs.glob("K6_s*"))
    cfg = load(runs[0])[2]
    split = make_split(cfg, "test", cfg["dataset"]["test_seed"])
    rows = {k: kind_mask(split.pre, k).numpy().nonzero()[0] for k in ("clear", "opaque_binary")}
    for r in runs:
        model, norm, cfg = load(r)
        o = predict(model, norm.apply(split.pre))
        pk = load_peaks(cfg, norm, o)
        print(f"[VTLA_TOUCH] {r.name}")
        report_clear(cfg, split, o, norm.std[LOAD], pk, rows["clear"])
        report_binary(cfg, split, pk, rows["opaque_binary"])
