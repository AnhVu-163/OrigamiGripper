"""Toi uu thiet ke gripper: python opt.py <ten_bo_trong_so> [seed]"""
import sys, json, numpy as np
from scipy.optimize import differential_evolution
import core, grip, evalgrip

NAMES = core.NAMES
BOUNDS = [(2.5, 12), (2.5, 12), (10, 35), (6, 18), (10, 70), (4, 18), (25, 150)]
SPAN, WIDTH = 155.5, 78.0          # kho tam cua "new design" (khong duoc lon hon)
WS, TREF, FOLD_MAX = (15, 30, 45), 2.0, 130.0
WEIGHTS = {  # F, G60, depth, fold, parallel, T0
    "canbang":  (1.0, 0.5, 0.3, 0.3, 0.5, 0.5),
    "lucmanh":  (2.0, 0.2, 0.2, 0.2, 0.3, 0.3),
    "momrong":  (0.6, 1.5, 0.6, 0.3, 0.3, 0.3),
}


def assess(p, full=False):
    """Tra ve dict chi so; v = muc vi pham rang buoc (0 = dat)."""
    v = 0.0
    F0 = core.flat(p)
    span, width = 2 * abs(F0["L"][0]), 2 * F0["E"][1]
    v += max(0, span - SPAN) / 10 + max(0, width - WIDTH) / 10 + max(0, p["wt"] - p["gy"] - p["b"]) / 5
    m = evalgrip.metrics(p, check_collision=False, ds=0.5)
    if "T" not in m:
        return dict(v=v + 50, why=m["why"])
    if m["gap_end"] > 0.5 or "MA" not in m:
        return dict(v=v + 10 + max(m["gap_end"], 0) / 10, why=m["why"])
    T = m["T"]; s, t1, psi, phi, gap, E = T.T
    Fs, poses, T0s, zmax, foldm = [], [], [], m["z_E"], m["fold_max"]
    for w in WS:
        c = grip.grip_curve(p, w, T, Tmax=TREF * 1.05, dq=np.radians(1.0), nmax=150)
        if len(c) < 3 or c[-1, 0] < TREF:
            v += 2.0; Fs.append(0.0); T0s.append(1.0); continue
        Fs.append(float(np.interp(TREF, c[:, 0], c[:, 1])))
        T0s.append(float(c[0, 0]))
        tq = np.array([np.interp(TREF, c[:, 0], c[:, 3])]); pq = np.array([np.interp(TREF, c[:, 0], c[:, 4])])
        P, ph, ok = core.pose(p, tq, pq)
        Fd = core.folds(P, tq, pq, ph)
        foldm = max(foldm, max(np.degrees(np.abs(x)).max() for x in Fd.values()))
        zmax = max(zmax, P["E"][0, 2])
        poses.append((P, 0))
    v += max(0, foldm - FOLD_MAX) / 10 + max(0, zmax + 5 - p["H"]) / 5
    if v > 0 and not full:
        return dict(v=v, why="rang buoc")
    P, _, _ = core.pose(p, t1, psi)
    hits = set()
    for i in np.unique(np.linspace(0, len(s) - 1, 4).astype(int)):
        hits |= evalgrip.collisions(*evalgrip.mesh(p, P, i))
    for Pq, i in poses:
        hits |= evalgrip.collisions(*evalgrip.mesh(p, Pq, i))
    v += 3.0 * len(hits)
    r = dict(v=v, F=float(np.mean(Fs)), Fs=Fs, T0=float(np.mean(T0s)), G60=float(m["G60"]), depth=float(m["depth"]),
             fold=float(foldm), phi40=float(m["phi40"]), s_end=float(m["s_end"]), MA=float(m["MA"]),
             R2=float(m["R2"]), span=float(span), width=float(width), hits=sorted(hits), phi_end=float(m["phi_end"]), zmax=float(zmax))
    return r


REF = assess(core.BASE, full=True)


def score(r, w):
    if r.get("F", 0) <= 0:
        return -50
    a, b, c, d, e, f = w
    return (a * np.log(r["F"] / REF["F"]) + b * np.log(r["G60"] / REF["G60"]) + c * np.log(r["depth"] / REF["depth"])
            - d * np.log(r["fold"] / REF["fold"]) - e * ((r["phi40"] - 90) / 30) ** 2 - f * np.log(r["T0"] / REF["T0"]))


def cost(x, wname):
    p = dict(zip(NAMES, x))
    try:
        r = assess(p)
    except Exception:
        return 1e3
    if r["v"] > 0:
        return 100 + r["v"]
    return -score(r, WEIGHTS[wname])


if __name__ == "__main__":
    wn = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    print("REF", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in REF.items()}, flush=True)
    x0 = [core.BASE[k] for k in NAMES]
    res = differential_evolution(cost, BOUNDS, args=(wn,), x0=x0, popsize=9, maxiter=45, tol=1e-4, seed=seed,
                                 workers=11, updating="deferred", polish=False, mutation=(0.4, 0.9), recombination=0.8,
                                 callback=lambda xk, convergence=0: print("  best", np.round(xk, 2), round(cost(xk, wn), 3), flush=True))
    p = dict(zip(NAMES, map(float, res.x)))
    r = assess(p, full=True)
    json.dump(dict(p=p, r=r, J=score(r, WEIGHTS[wn]), ref=REF), open(f"best_{wn}.json", "w"), indent=1)
    print("DONE", wn, {k: round(v, 2) for k, v in p.items()}, "J", round(score(r, WEIGHTS[wn]), 3), r, flush=True)
