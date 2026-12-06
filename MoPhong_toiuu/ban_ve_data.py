"""So lieu ban ve: toa do, chieu dai nep, goc phang, goc gap, kiem tra ban lam tron."""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import core, embrace as em, evalgrip
import finalize_embrace as fe

def flat(p):
    gx, gy, a, b = p["gx"], p["gy"], p["a"], p["b"]; cx = gx + a
    f = dict(C=(-cx, gy), D=(-gx, gy + b), E=(-gx, gy + 3 * b), A=(-cx, gy + 2 * b), B=(-cx - a, gy + b))
    Bx, By = f["B"]
    f["X"] = (Bx - p["lx"] * np.cos(p["gam"]), By + p["lx"] * np.sin(p["gam"]))
    f["L"] = (Bx - p["lf"], p["wt"])
    return {k: np.array(v) for k, v in f.items()}

def sector(f, v, nb):
    """Goc giua cac tia lien tiep tai dinh v."""
    ang = sorted((np.degrees(np.arctan2(*(q - f[v])[::-1])) % 360, n) for n, q in nb.items())
    return [(ang[i][1], ang[(i + 1) % len(ang)][1], (ang[(i + 1) % len(ang)][0] - ang[i][0]) % 360) for i in range(len(ang))]

def check(p, name):
    em.setp(p)
    T = fe.trace(p)
    st = em.state(p, T[:, 1], T[:, 2])
    tipx = em.chain(p, st["phi"], st["th"])[2][:, 0]
    n = int(np.argmax(tipx <= 2.0))
    print(f"[{name}] s dong {T[n,0]:.1f} phi {np.degrees(st['phi'][n]):.1f} rho {np.degrees(st['th'][n]-st['phi'][n]):.1f}")
    hits = set()
    for i in np.linspace(0, n, 12).astype(int):
        hits |= evalgrip.collisions(*em.mesh(p, st["P"], st["th"], i))
    print("  va cham hanh trinh tu do:", sorted(hits))
    for D in (30, 40, 50, 60, 70, 80):
        r = em.embrace(p, D, T)
        h = set()
        if r.get("q") is not None:
            q = r["q"]; s1 = em.state(p, q[:1], q[1:])
            h = evalgrip.collisions(*em.mesh(p, s1["P"], s1["th"], 0))
        print(f"  D={D}: ok={r['ok']} wrap={r['wrap']:.0f} hook={r.get('hook')} nc={r.get('nc')} F=({r['F1']:.2f},{r['F2']:.2f}) why={r['why']} va cham={sorted(h)}")
    return T, st, n

p = json.load(open("embrace_best_1.json"))["p"]
f = flat(p)
print("Toa do:", {k: tuple(np.round(v, 2)) for k, v in f.items()})
L = lambda u, v: float(np.linalg.norm(f[u] - f[v]))
for u, v in ("AE", "AX", "XL", "AC", "AD", "CD", "DE", "BC", "AB", "BX"):
    print(f"|{u}{v}| = {L(u, v):.2f}")
print("CC'", 2 * f["C"][1], "BB'", 2 * f["B"][1], "LL'", 2 * f["L"][1], "CI", 2 * -f["C"][0], "DG", 2 * -f["D"][0])
Cm, Dm, Bm = f["C"] * [1, -1], f["D"] * [-1, 1], f["B"] * [1, -1]
g = dict(f); g.update(Cm=Cm, Dm=Dm, Bm=Bm, Cx=f["C"] * [-1, 1], Ex=f["E"] * [-1, 1])
print("Goc C", sector(g, "C", {k: g[k] for k in ("A", "B", "D", "Cm", "Cx")}))
print("Goc D", sector(g, "D", {k: g[k] for k in ("A", "C", "E", "Dm")}))
print("Goc A", sector(g, "A", {k: g[k] for k in ("B", "C", "D", "E", "X")}))
print("Goc B", sector(g, "B", {k: g[k] for k in ("A", "C", "X", "Bm")}))
print("Goc X", sector(g, "X", {k: g[k] for k in ("A", "B", "L")}))
print("Goc L (XL voi LL')", np.degrees(np.arctan2(*(f["X"] - f["L"])[::-1])))
T, st, n = check(p, "goc")
F = core.folds(st["P"], T[:, 1], T[:, 2], st["phi"])
print("Goc gap max (0..dong):", {k: round(float(np.degrees(np.abs(v[:n + 1]).max()))) for k, v in F.items()})
print("MV", fe.mv_geo(p, T))
print("cap L0 moi nhanh", np.hypot(p["gy"] + 3 * p["b"], p["H"]), "zmax E", st["P"]["E"][:n + 1, 2].max())
print("do sau", -min(em.chain(p, st["phi"], st["th"])[2][:n + 1, 1]))
pr = dict(p)
for k in ("gx", "gy", "a", "b", "lf", "wt", "H", "lx"):
    pr[k] = round(p[k], 1)
pr["gam"] = np.radians(round(np.degrees(p["gam"]), 1))
print("Lam tron:", {k: round(v, 3) for k, v in pr.items()})
check(pr, "lam tron 0.1")
