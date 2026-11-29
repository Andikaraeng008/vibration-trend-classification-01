"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...], "values": [...]}
Writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output): {"label": ..., "onset_time": ...}.

Approach (log10 domain, robust medians throughout):
  1. Split off low inactive (floor) readings: the largest log gap whose
     low side is genuinely floor-level (median < 0.15, max < 0.20).
     Long low runs are floor (excluded); isolated low singles are glitches
     (kept as timestamps, values ignored).
  2. Rules A/B: <15 active readings, or active span < 14 days, is
     insufficient_data and takes precedence over any shape.
  3. Window medians (<=40 windows) give the baseline E (first windows),
     end level L, smoothed peaks P (2- and 3-window), and a two-sample
     change-point Dmax. A departure needs Dmax > thr or a mid-series peak
     above its own threshold.
  4. Shape: the end level returning toward baseline means spike_recovery
     (50% level, first-crossing midpoint). Otherwise a rising settled
     level means sustained_rise (low-threshold crossing, requiring the
     next windows to keep increasing); a flat settled level means
     step_stable (70% level, first crossing confirmed by 2 of the next
     3 readings, midpoint with the previous reading).
  5. Rule C / confirmation: a departure seen only in the last few
     readings, or with too few post-onset readings / too short a post
     span, is insufficient_data.
Only the Python standard library is used. Deterministic: no randomness,
no dict-order or time dependence.
"""
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(a):
    return statistics.median(a)


def mad_sigma(diffs):
    """Robust sigma of a diff series: MAD around its own median."""
    if not diffs:
        return 0.05
    c = med(diffs)
    return 1.4826 * med([abs(d - c) for d in diffs]) / math.sqrt(2)


def classify(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    # ---- 1. floor split: largest log gaps, low side must be floor-level ----
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    gaps = [(sy[k + 1] - sy[k], k) for k in range(n - 1)
            if sy[k + 1] - sy[k] >= 0.15]
    gaps.sort(reverse=True)
    split_k = None
    for _, k in sorted(gaps[:10], key=lambda g: -g[1]):
        low = [v[i] for i in order[:k + 1]]
        if med(low) < 0.15 and max(low) < 0.20:
            split_k = k
            break
    floor = set()
    glitch = set()
    if split_k is not None:
        lowset = set(order[:split_k + 1])
        run = 0
        idxs = []
        for i in range(n + 1):
            if i < n and i in lowset:
                run += 1
                idxs.append(i)
            else:
                if run >= 2:
                    floor.update(idxs)
                elif run == 1:
                    glitch.update(idxs)
                run = 0
                idxs = []
    act = [i for i in range(n) if i not in floor]
    aval = [i for i in act if i not in glitch]
    # ---- 2. rules A/B (take precedence over any shape) ----
    if len(act) < 15:
        return "insufficient_data", None
    if t[act[-1]] - t[act[0]] < 14:
        return "insufficient_data", None
    # ---- 3. window medians ----
    m = len(aval)
    T = [t[i] for i in aval]
    Y = [y[i] for i in aval]
    K = max(8, min(40, m // 3)) if m >= 24 else max(4, m // 3)
    w = m // K
    K = m // w
    M = []
    Tc = []
    wrange = []
    for k in range(K):
        a = k * w
        b = m if k == K - 1 else (k + 1) * w
        M.append(med(Y[a:b]))
        Tc.append(med(T[a:b]))
        wrange.append((a, b))
    sig_w = max(mad_sigma([M[i + 1] - M[i] for i in range(K - 1)]), 0.005)
    q = 5 if K >= 10 else max(1, K // 4)
    E = med(M[:q])
    L = med(M[-q:])
    P2 = max(med(M[k:k + 2]) for k in range(K - 1)) if K >= 2 else max(M)
    pk2 = max(range(K - 1), key=lambda k: med(M[k:k + 2])) if K >= 2 else 0
    P3 = max(med(M[k:k + 3]) for k in range(K - 2)) if K >= 3 else max(M)
    pk3 = max(range(K - 2), key=lambda k: med(M[k:k + 3])) if K >= 3 else 0
    P = max(P2, P3)
    pk = pk2 if P2 >= P3 else pk3
    thr = max(0.05, min(1.75 * sig_w, 0.09))
    Dmax = 0.0
    jstar = None
    for j in range(3, K - 2):
        dj = abs(med(M[j:]) - med(M[:j]))
        if dj > Dmax:
            Dmax = dj
            jstar = j
    # ---- departure? ----
    level_shift = Dmax > thr
    peak_thr = max(0.08, 2.0 * sig_w)
    peak_shift = (P - min(E, L) > peak_thr) and (1 <= pk <= K - 2)
    if not level_shift and not peak_shift:
        return "no_change", None
    if L - E < -thr and P - E <= thr:
        return "no_change", None
    E0 = E
    if jstar is not None:
        E0 = min(E, med(M[:jstar]))

    def above(k):
        return M[k] > E0 + thr

    k0 = None
    for k in range(K):
        if above(k):
            after = sum(1 for j in range(k + 1, min(K, k + 4)) if above(j))
            if after >= 2 or (K - k <= 2 and M[k] > E0 + 2 * thr):
                k0 = k
                break
    if k0 is None:
        # short spike: only one window is elevated; the peak test already
        # established a genuine elevation, so take the first window above
        if peak_shift and (L - E0 < 0.5 * (P - E0)):
            for k in range(K):
                if above(k):
                    k0 = k
                    break
        if k0 is None:
            return "no_change", None
    post_start = wrange[k0][0]
    post_n = m - post_start
    post_span = T[-1] - T[post_start]
    # ---- rule C / confirmation ----
    if post_n <= 5:
        pre_t = T[post_start - 1] if post_start > 0 else T[0]
        if T[-1] - (pre_t + T[post_start]) / 2 < 7:
            return "insufficient_data", None
    if post_n < 7 or post_span < 14:
        return "insufficient_data", None
    # ---- shape: spike = end level back toward baseline ----
    if L - E0 < 0.5 * (P - E0):
        lvl = E0 + 0.5 * (P - E0)
        j = next((i for i in range(m)
                  if Y[i] > lvl and T[i] >= Tc[k0] - 7), None)
        if j is None or j == 0:
            return "spike_recovery", Tc[k0]
        return "spike_recovery", (T[j - 1] + T[j]) / 2
    # ---- rise vs step: settled post level vs end level (skips the ramp) ----
    post = M[k0:]
    qq = max(1, len(post) // 5)
    early_post = med(post[qq:2 * qq]) if len(post) >= 2 * qq else med(post[:qq])
    late_post = med(post[-qq:])
    if late_post - early_post > max(0.06, 2.0 * sig_w):
        # sustained rise: low threshold, next windows must keep increasing
        lvl_r = E0 + max(0.03, 1.75 * sig_w)
        kr = None
        for k in range(max(0, k0 - 2), K - 2):
            if (M[k] > lvl_r and M[k + 1] > lvl_r and M[k + 2] > lvl_r
                    and M[k + 2] > M[k]):
                kr = k
                break
        if kr is None:
            kr = k0
        if kr > 0 and M[kr - 1] < lvl_r < M[kr]:
            frac = (lvl_r - M[kr - 1]) / (M[kr] - M[kr - 1])
            frac = max(0.0, min(1.0, frac))
            return "sustained_rise", Tc[kr - 1] + frac * (Tc[kr] - Tc[kr - 1])
        return "sustained_rise", Tc[kr]
    # ---- step: first reading above 70% level, 2 of the next 3 confirm ----
    lvl = E0 + 0.7 * (L - E0)
    j = None
    for i in range(m - 3):
        if Y[i] > lvl and T[i] >= Tc[k0] - 7:
            if sum(1 for h in range(i + 1, i + 4) if Y[h] > lvl) >= 2:
                j = i
                break
    if j is None or j == 0:
        return "step_stable", Tc[k0]
    return "step_stable", (T[j - 1] + T[j]) / 2


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = classify(t, v)
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
