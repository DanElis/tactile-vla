"""Event detection from held-out predictions. Only independently flagged fractures are positives."""
import math

import numpy as np


def kde(errors, reference):
    """Gaussian KDE with Scott bandwidth fitted on historical held-out B residuals."""
    x = reference.ravel()
    h = max(x.std()*len(x)**(-.2), 1e-6)
    return np.concatenate([
        np.log(len(x)*h*math.sqrt(2*np.pi)) -
        np.logaddexp.reduce(-.5*((block[:, None]-x)/h)**2, axis=1)
        for block in np.array_split(errors.ravel(), max(1, errors.size//128))
    ]).reshape(errors.shape)


def single(params, reference):
    _, mu, sd, y = params
    err = np.abs(y-mu[:, 0])
    mae = err.mean(2)
    return dict(absolute=mae, standardized=(err/sd[:, 0]).mean(2),
                kde=kde(mae, reference))


def average_precision(scores, y):
    if not y.any() or y.all():
        return None
    order = np.argsort(-scores)
    end = np.r_[np.diff(scores[order]) != 0, True]
    tp = np.cumsum(y[order])[end]
    precision = tp/np.arange(1, len(y)+1)[end]
    return float((precision*np.diff(tp, prepend=0)).sum()/tp[-1])


def operating_point(records):
    # Event time is the first flagged physics tick, relative to the close.
    # Require the full 200 ms after onset. One detection per event.
    peaks = []
    for r, scores in records:
        if r["validation"] and r["kind"] == "event":
            peaks.append(scores[window(r)].max())
    if not peaks:
        return None
    return float(sorted(peaks, reverse=True)[math.ceil(.9*len(peaks))-1])


def window(row):
    ticks = 2*np.arange(1, 61)
    return (ticks >= row["onset"]) & (ticks < row["onset"]+24)


def report(records, threshold):
    test = [(r, x) for r, x in records if not r["validation"] and r["kind"] in ("normal", "event")]
    truth = np.array([r["kind"] == "event" for r, x in test], dtype=bool)
    result = dict(threshold=threshold, events=int(truth.sum()), normal=int((~truth).sum()),
                  AP=average_precision(np.array([x.max() for r, x in test]), truth))
    if threshold is None:
        return dict(**result, status="UNAVAILABLE: no validation events")
    delays, fp = [], {}
    for r, scores in test:
        if r["kind"] == "event":
            hit = np.flatnonzero((scores >= threshold) & window(r))
            if len(hit):
                delays.append(float((2*(hit[0]+1)-r["onset"])*1000/120))
        else:
            fp.setdefault(r["label"], []).append(bool((scores >= threshold).any()))
    result.update(missed=int(truth.sum())-len(delays),
                  recall=float(len(delays)/truth.sum()) if truth.any() else None,
                  delay_ms=delays, false_alarm={k: float(np.mean(v)) for k, v in fp.items()})
    return dict(**result, status="OK" if truth.any() and not truth.all() else "UNAVAILABLE: test classes")


def evaluate(tasks):
    result = {}
    for method in ("absolute", "standardized", "kde", "surprise"):
        result[method] = []
        for seed in range(10):
            records = {t: list(zip(rows, scores[method][seed], strict=True))
                       for t, (rows, scores) in tasks.items()}
            pool = sum(records.values(), [])
            threshold = operating_point(pool)
            result[method].append(dict(seed=seed, pooled=report(pool, threshold),
                tasks={t: report(v, threshold) for t, v in records.items()},
                individual={t: report(v, operating_point(v)) for t, v in records.items()}))
    return result
