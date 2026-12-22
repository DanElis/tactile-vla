#!/usr/bin/env python3
"""Разбор неудач серии experiments.sh простыми словами + видео в одну папку.

    python3 scripts/explain_failures.py 20-n16          # серия N=20 с N0VTLA_RENDER=n16
    python3 scripts/explain_failures.py 20 --no-videos  # старая серия, только таблица
Пишет runs/failures-<метка>.md; видео всех неудач и одного успеха на условие — в runs/videos-<метка>/ (в git не идут).
Глубина и наклон — относительно оси отверстия (оно наклонено на 30°), в момент остановки эпизода.
"""
import argparse, json, math, re, shutil
from pathlib import Path

ORDER = "base chunk25 chunk10 chunk10long speed05 speed2 fric025 noise25 aim5".split()


def tilt_deg(q):  # угол между осью пробирки и осью отверстия (кватернион wxyz)
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z or 1.0
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y) / n))))


def verdict(m, depth, tilt):
    if m.get("early_stop"):
        return "осталась под углом (похоже, упёрлась) и проскользнула в пальцах" if tilt > 20 else "проскользнула в пальцах"
    if depth >= 40:
        return "вошла на глубину, но не выполнено другое условие успеха"
    return "закончился лимит действий"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="хвост метки после _n: 20-n16, 20, 2")
    ap.add_argument("--runs", default=str(Path(__file__).resolve().parent.parent / "runs"))
    ap.add_argument("--no-videos", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    found = {}
    for d in sorted(runs.glob(f"*_exp_*_n{a.tag}")):
        name = re.fullmatch(r"\d+_\d+_exp_(.+)_n" + re.escape(a.tag), d.name)
        if name and (d / "metadata.json").exists() and "Final Result" in (d / "log.log").read_text(errors="replace"):
            found[name[1]] = d  # самый свежий прогон условия
    if not found:
        raise SystemExit(f"[N0VTLA] нет законченных прогонов *_exp_*_n{a.tag} в {runs}")
    vids = runs / f"videos-{a.tag}"
    copied, missing = 0, 0
    out = ["| Условие | Seed | Отверстие | Вошла, мм (нужно 40) | Наклон к оси, ° | Что случилось |", "|---|---|---|---|---|---|"]
    side = ["", "| Условие | Успех: отверстие A | Успех: отверстие B | Типичный успех: глубина, наклон |", "|---|---|---|---|"]
    for e in sorted(found, key=lambda x: (ORDER.index(x) if x in ORDER else 99, x)):
        d, cnt, good, took = found[e], {"A": [0, 0], "B": [0, 0]}, [], False
        src = re.search(r"^source: (.+)$", (d / "env.txt").read_text(errors="replace"), re.M)
        for seed, m in json.loads((d / "metadata.json").read_text()).items():
            ok, s = m.get("result") == "success", "A" if m.get("rotate", 0) == 0 else "B"
            cnt[s][0] += ok
            cnt[s][1] += 1
            r = m.get("rel_pose")
            depth, tilt = (-r[2] * 1000, tilt_deg(r[3:7])) if r else (float("nan"),) * 2
            if ok:
                good.append((depth, tilt))
            else:
                out.append(f"| {e} | {seed} | {s} | {depth:.0f} | {tilt:.0f} | {verdict(m, depth, tilt)} |")
            if not a.no_videos and src and (not ok or not took):
                f = Path(src[1]) / "video" / f"{seed}_{'success' if ok else 'failed'}.mp4"
                if f.exists():
                    vids.mkdir(exist_ok=True)
                    shutil.copy2(f, vids / f"{e}_{f.name}")
                    copied, took = copied + 1, took or ok
                else:
                    missing += 1
        med = sorted(good)[len(good) // 2] if good else None
        side.append(f"| {e} | {cnt['A'][0]}/{cnt['A'][1]} | {cnt['B'][0]}/{cnt['B'][1]} | " + (f"{med[0]:.0f} мм, {med[1]:.0f}° |" if med else "– |"))
    text = "\n".join(out + side + ["", "Отверстие наклонено на 30°: A и B — в противоположные стороны (metadata rotate 0 и π).", ""])
    (runs / f"failures-{a.tag}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[N0VTLA] таблица: {runs / f'failures-{a.tag}.md'}")
    if not a.no_videos:
        print(f"[N0VTLA] видео: {vids} (скопировано {copied}, не найдено {missing})")


if __name__ == "__main__":
    main()
