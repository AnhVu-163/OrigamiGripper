"""Toi uu ngon 2 dot om vat: python opt_embrace.py <seed>
Muc tieu: om duoc dai vat D = 30..70 mm, uu tien ca 2 dot cung cham, dau ngon moc qua duoi tam vat."""
import sys, json, numpy as np
from scipy.optimize import differential_evolution
import core, embrace as em, evalgrip

NAMES = ("gx", "gy", "a", "b", "lf", "wt", "H", "gam", "lx")
BOUNDS = [(2.5, 12), (4, 12), (12, 38), (6, 18), (12, 60), (7, 18), (25, 150), (np.radians(60), np.radians(86)), (6, 25)]
SPAN, WIDTH = 155.5, 78.0
DS = (30, 40, 50, 60, 70)


def assess(p, full=False):
    em.setp(p)
    v = 0.0
    yB = p["gy"] + p["b"]
    span = 2 * (p["gx"] + 2 * p["a"] + p["lf"])
    width = 2 * max(p["gy"] + 3 * p["b"], yB + p["lx"] * np.sin(p["gam"]))
    v += max(0, span - SPAN) / 10 + max(0, width - WIDTH) / 10
    v += max(0, p["wt"] - yB - p["lx"] * np.sin(p["gam"])) / 5 + max(0, p["lx"] * np.cos(p["gam"]) - p["lf"]) / 5
    if v > 0:
        return dict(v=v)
    T = core.trace(p, ds=0.5, stop_gap=-300, s_max=70)
    if len(T) < 8:
        return dict(v=20.0)
    res, poses = [], []
    for D in DS:
        r = em.embrace(p, D, T, dq=np.radians(1.0))
        res.append(r)
        if r.get("q") is not None:
            poses.append(r["q"])
    P, _, _ = core.pose(p, T[:, 1], T[:, 2])
    zmax = max(P["E"][:, 2].max(), max([core.pose(p, q[:1], q[1:])[0]["E"][0, 2] for q in poses], default=0))
    v += max(0, zmax + 5 - p["H"]) / 5
    if v > 0 and not full:
        return dict(v=v)
    sc = 0.0
    for r in res:
        if r["ok"] and r.get("hook") and min(r["F1"], r["F2"]) >= 0:
            sc += min(r["wrap"], 300) / 180 * (1.5 if r["nc"] == 2 else 1.0)
        elif r["ok"]:
            sc += 0.2 * min(r["wrap"], 180) / 180
        elif r.get("nc") == -1:
            sc += 0.6                                     # nhot long: 2 dau ngon gap nhau duoi vat
    sc /= len(DS)
    hits = set()
    if sc > 0.5 or full:
        for q in poses:
            st = em.state(p, q[:1], q[1:])
            hits |= evalgrip.collisions(*em.mesh(p, st["P"], st["th"], 0))
        st = em.state(p, T[:, 1], T[:, 2])
        tipx = em.chain(p, st["phi"], st["th"])[2][:, 0]
        n = int(np.argmax(tipx <= 0)) if (tipx <= 0).any() else len(T) - 1
        for i in np.linspace(0, max(n - 1, 0), 4).astype(int):
            hits |= evalgrip.collisions(*em.mesh(p, st["P"], st["th"], i))
    v += 3.0 * len(hits)
    return dict(v=v, score=sc, res=[{k: x for k, x in r.items() if k not in ("path", "q")} for r in res],
                hits=sorted(hits), span=span, width=width, zmax=float(zmax))


def cost(x):
    p = dict(zip(NAMES, x))
    try:
        r = assess(p)
    except Exception:
        return 1e3
    return 100 + r["v"] if r["v"] > 0 else -r["score"]


if __name__ == "__main__":
    seed = int(sys.argv[1])
    x0 = [3.84, 4.06, 19.02, 11.55, 35.5, 12.38, 46.0, np.radians(80), 14.0]
    res = differential_evolution(cost, BOUNDS, x0=x0, popsize=8, maxiter=40, tol=1e-4, seed=seed, workers=11,
                                 updating="deferred", polish=False, mutation=(0.4, 0.9), recombination=0.8,
                                 callback=lambda xk, convergence=0: print("  best", np.round(xk, 2), round(cost(xk), 3), flush=True))
    p = dict(zip(NAMES, map(float, res.x)))
    r = assess(p, full=True)
    json.dump(dict(p=p, r=r), open(f"embrace_best_{seed}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("DONE", {k: round(v, 2) for k, v in p.items()}, "score", r.get("score"), flush=True)
    for x in r.get("res", []):
        print({k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in x.items()}, flush=True)
