"""Toi uu voi rang buoc che tao: python tune.py <ten> <depth_min> <seed>
ban le C-C' >= 8 mm (gy >= 4), dau ngon >= 14 mm (wt >= 7), do sau khi khep >= depth_min."""
import sys, json, numpy as np
from scipy.optimize import differential_evolution
import core, opt

BOUNDS = list(opt.BOUNDS); BOUNDS[1] = (4.0, 12); BOUNDS[5] = (7.0, 18)
W = (1.0, 0.5, 0.3, 0.3, 0.5, 0.5)


def cost(x, dmin):
    try:
        r = opt.assess(dict(zip(opt.NAMES, x)))
    except Exception:
        return 1e3
    if r["v"] > 0:
        return 100 + r["v"]
    if r["depth"] < dmin:
        return 50 + (dmin - r["depth"])
    return -opt.score(r, W)


if __name__ == "__main__":
    name, dmin, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    x0 = np.clip([4.5, 4.0, 18.5, 11.5, 33.0 if dmin > 40 else 25.0, 7.0, 45.0], *zip(*BOUNDS))
    res = differential_evolution(cost, BOUNDS, args=(dmin,), x0=x0, popsize=8, maxiter=35, tol=1e-4, seed=seed, workers=6,
                                 updating="deferred", polish=False, mutation=(0.4, 0.9), recombination=0.8,
                                 callback=lambda xk, convergence=0: print("  best", np.round(xk, 2), flush=True))
    p = dict(zip(opt.NAMES, map(float, res.x)))
    r = opt.assess(p, full=True)
    json.dump(dict(p=p, r=r, J=opt.score(r, W), ref=opt.REF), open(f"best_{name}.json", "w"), indent=1, default=float)
    print("DONE", name, {k: round(v, 2) for k, v in p.items()}, r, flush=True)
