"""So lieu cho ket cau servo: luc cang, khoang trong dat cot, anh huong H."""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import core, embrace as em, evalgrip
import finalize_embrace as fe

p = json.load(open("embrace_best_1.json"))["p"]
em.setp(p)
T = fe.trace(p)
s, E = T[:, 0], T[:, 5]
st = em.state(p, T[:, 1], T[:, 2])
tipx = em.chain(p, st["phi"], st["th"])[2][:, 0]
n = int(np.argmax(tipx <= 2.0))
Tf = np.gradient(E, s)
print("Hanh trinh s", s[n], "n", n, "E", E[n])
for v in (1, 2, 3, 5, 10, 20, 30, 40, 49):
    i = int(np.argmin(abs(s - v)))
    print(f" s={s[i]:.1f} Tfree={Tf[i]:.3f} k/mm phi={np.degrees(st['phi'][i]):.1f} rho={np.degrees(st['th'][i]-st['phi'][i]):.1f} Ey={st['P']['E'][i,1]:.1f} Ez={st['P']['E'][i,2]:.1f}")
print("Tfree max", Tf[:n + 1].max(), "tai s", s[int(np.argmax(Tf[:n + 1]))])

print("Luc om theo T:")
poses = [(st["P"], st["th"], i) for i in np.linspace(0, n, 40).astype(int)]
for D in (40, 50, 60, 70, 80):
    row = []
    for Tm in (1, 2, 3, 4, 6):
        r = em.embrace(p, D, T, Tmax=Tm)
        row.append(f"T={Tm}: ok={r['ok']} F={r['F2']:.2f} s={r.get('s_end', 0):.1f} wrap={r['wrap']:.0f} {r['why']}")
        if r.get("q") is not None:
            q = r["q"]; s1 = em.state(p, q[:1], q[1:]); poses.append((s1["P"], s1["th"], 0))
    print(" D", D, " | ".join(row))

# khoang trong tren mat +z
w = [(i / 12, j / 12) for i in range(13) for j in range(13 - i)]
W = np.array([(1 - u - v, u, v) for u, v in w])
pts = []
for P, th, i in poses:
    V, Tr, lab = em.mesh(p, P, th, i)
    keep = [k for k, l in enumerate(lab) if l != "center"]
    pts.append(np.einsum("kw,nwd->nkd", W, V[Tr[keep]]).reshape(-1, 3))
pts = np.vstack(pts)
up = pts[pts[:, 2] > 0.2]
print("z cao nhat cua vat lieu:", up[:, 2].max())
for wx in (4, 8, 12, 20, 30):
    r = []
    for z0, z1 in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 45)):
        m = (np.abs(up[:, 0]) < wx) & (up[:, 2] >= z0) & (up[:, 2] < z1)
        r.append(f"z{z0}-{z1}: {np.abs(up[m, 1]).min():.1f}" if m.any() else f"z{z0}-{z1}: tu do")
    print(" |x|<", wx, " nua rong y cho phep ", "; ".join(r))

# khoang cach cap toi tam
def cable_clear(P, th, i):
    V, Tr, lab = em.mesh(p, P, th, i)
    keep = [k for k, l in enumerate(lab) if not l.startswith("strip")]
    q = np.einsum("kw,nwd->nkd", W, V[Tr[keep]]).reshape(-1, 3)
    Ey, Ez = P["E"][i, 1], P["E"][i, 2]
    t = np.linspace(0.02, 1, 60)[:, None]
    c = np.array([0, Ey, Ez]) + t * (np.array([0, 0, p["H"]]) - np.array([0, Ey, Ez]))
    return np.linalg.norm(q[:, None] - c[None], axis=2).min()
print("Khe cap-tam nho nhat:", min(cable_clear(*x) for x in poses[::4]))
# goc giua dai va cap tai E (0 = thang hang)
for i in np.linspace(0, n, 6).astype(int):
    Dp, Ep = st["P"]["D"][i], st["P"]["E"][i]
    d = (Ep - Dp)[1:]; c = np.array([-Ep[1], p["H"] - Ep[2]])
    a = np.degrees(np.arccos(d @ c / np.linalg.norm(d) / np.linalg.norm(c)))
    print(f" s={s[i]:.1f} goc dai-cap {a:.0f} deg, phuong cap so voi z {np.degrees(np.arctan2(Ep[1], p['H'] - Ep[2])):.1f}")

print("Anh huong H:")
for H in (50, 60, 80, 100, 123.24, 150):
    q = dict(p, H=H); em.setp(q)
    Tq = fe.trace(q)
    stq = em.state(q, Tq[:, 1], Tq[:, 2])
    tx = em.chain(q, stq["phi"], stq["th"])[2][:, 0]
    k = int(np.argmax(tx <= 2.0)) if (tx <= 2).any() else len(Tq) - 1
    hits = set()
    for i in np.linspace(0, k, 8).astype(int):
        hits |= evalgrip.collisions(*em.mesh(q, stq["P"], stq["th"], i))
    out = []
    for D in (40, 60, 80):
        r = em.embrace(q, D, Tq)
        out.append(f"D{D}: {r['ok']} wrap {r['wrap']:.0f} hook {r.get('hook')} F {r['F2']:.2f} {r['why']}")
    print(f" H={H}: dong={tx[k] <= 2} s={Tq[k,0]:.1f} rho={np.degrees(stq['th'][k]-stq['phi'][k]):.0f} va cham {sorted(hits)} | " + " | ".join(out))
