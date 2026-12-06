"""Quet vi tri dan cap (H, yg) cho vo gon: python compact_sweep.py"""
import sys, json, numpy as np
from multiprocessing import Pool
import core, embrace as em, evalgrip
import finalize_embrace as fe
P0 = json.load(open("embrace_best_1.json"))["p"]

def run(a):
    H, yg = a
    p = dict(P0, H=H, yg=yg)
    try:
        em.setp(p)
        T = fe.trace(p)
        if len(T) < 8:
            return f"H={H} yg={yg}: khong gap"
        st = em.state(p, T[:, 1], T[:, 2])
        tip = em.chain(p, st["phi"], st["th"])[2]
        closed = (tip[:, 0] <= 2).any()
        n = int(np.argmax(tip[:, 0] <= 2)) if closed else len(T) - 1
        hits = set()
        for i in np.linspace(0, n, 8).astype(int):
            hits |= evalgrip.collisions(*em.mesh(p, st["P"], st["th"], i))
        Tf = np.gradient(T[:, 5], T[:, 0])
        zm = st["P"]["E"][:n + 1, 2].max()
        o = []
        for D in (40, 60, 80):
            r = em.embrace(p, D, T)
            if r.get("q") is not None:
                q = r["q"]; s1 = em.state(p, q[:1], q[1:])
                hits |= evalgrip.collisions(*em.mesh(p, s1["P"], s1["th"], 0))
                zm = max(zm, s1["P"]["E"][0, 2])
            o.append(f"D{D} w{r['wrap']:.0f} F{r['F2']:.2f} s{r.get('s_end',0):.0f}{'' if r.get('hook') else ' nohook'} {r['why']}")
        return f"H={H} yg={yg}: dong={closed} s={T[n,0]:.1f} phi={np.degrees(st['phi'][n]):.0f} rho={np.degrees(st['th'][n]-st['phi'][n]):.0f} Tmax={Tf[:n+1].max():.2f} zE={zm:.1f} hit={sorted(hits)} | " + " | ".join(o)
    except Exception as e:
        return f"H={H} yg={yg}: loi {e!r}"

if __name__ == "__main__":
    G = [(H, yg) for H in (27, 30, 34, 40, 50) for yg in (0, 12, 24, 30, 36)]
    with Pool(10) as pool:
        for x in pool.imap(run, G):
            print(x, flush=True)
