"""Kiem tra khe ho giua cac chi tiet in (LienKet/*.stl) voi tam gap (day 2 mm) va cap o moi tu the: python kiemtra_lien_ket.py"""
import sys, json, glob, os, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from scipy.spatial import cKDTree
import core, embrace as em, finalize_embrace as fe
import lien_ket_cap as lc

HALF = 1.0


def read_stl(fn):
    b = open(fn, "rb").read(); n = int(np.frombuffer(b[80:84], "<u4")[0])
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("x", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float)


def sample(tri, h=0.35):
    out, nor = [], []
    for t in tri:
        e1, e2 = t[1] - t[0], t[2] - t[0]; nv = np.cross(e1, e2); A = np.linalg.norm(nv) / 2
        if A < 1e-9:
            continue
        k = max(2, int(np.ceil(np.sqrt(2 * A) / h)))
        u, v = np.meshgrid(np.arange(k + 1), np.arange(k + 1)); m = u + v <= k
        w = np.c_[u[m], v[m]] / k
        out.append(t[0] + w[:, :1] * e1 + w[:, 1:] * e2); nor.append(np.repeat(nv[None] / (2 * A), len(w), 0))
    return np.vstack(out), np.vstack(nor)


parts = {}
for fn in sorted(glob.glob("LienKet/0*.stl")):
    tri = read_stl(fn); S, N = sample(tri); parts[os.path.basename(fn)[:-4]] = (cKDTree(S), S, tri)


def winding(tri, Q):
    """So vong (1 = ben trong, 0 = ben ngoai) theo goc khoi."""
    w = np.zeros(len(Q))
    for k in range(0, len(Q), 400):
        q = Q[k:k + 400, None, None, :]
        a, b, c = (tri[None, :, j, :] - q[:, :, 0, :] for j in range(3))
        la, lb, lc_ = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        num = (a * np.cross(b, c)).sum(2)
        den = la * lb * lc_ + (a * b).sum(2) * lc_ + (a * c).sum(2) * lb + (b * c).sum(2) * la
        w[k:k + 400] = 2 * np.arctan2(num, den).sum(1) / (4 * np.pi)
    return w


def sdist(name, Q):
    """Khoang cach co dau: am neu diem nam trong chi tiet (chi xet diem gan be mat < 4 mm)."""
    tr, S, tri = parts[name]; d, _ = tr.query(Q)
    near = d < 4.0
    if near.any():
        inside = np.abs(winding(tri, Q[near])) > 0.5
        d = d.copy(); d[np.where(near)[0][inside]] *= -1
    return d


p, T, st, n = lc.p, lc.T, lc.st, lc.n
W = np.array([(1 - i / 10 - j / 10, i / 10, j / 10) for i in range(11) for j in range(11 - i)])
V0, Tr0, lab = em.mesh(p, st["P"], st["th"], 0)
keep = [a for a, l in enumerate(lab) if l != "center"]
flat = np.einsum("kw,nwd->nkd", W, V0[Tr0[keep]]).reshape(-1, 3)
dc = np.hypot(np.maximum(np.abs(flat[:, 0]) - (p["gx"] + p["a"]), 0), np.maximum(np.abs(flat[:, 1]) - p["gy"], 0))
far = dc > 3.0                                   # bo vung 3 mm quanh ban le noi voi tam giua
poses = [(st["P"], st["th"], i, f"s={T[i,0]:.0f}") for i in list(range(lc.i0, n + 1, 5)) + [n]]
for D in (40, 50, 60, 70, 80):
    for Tm in (1, 2, 3):
        r = em.embrace(p, D, T, Tmax=Tm); s1 = em.state(p, r["q"][:1], r["q"][1:])
        poses.append((s1["P"], s1["th"], 0, f"D{D}T{Tm}"))
worst = {k: (9e9, "") for k in parts}
for P, th, i, tag in poses:
    V, Tr, _ = em.mesh(p, P, th, i)
    Q = np.einsum("kw,nwd->nkd", W, V[Tr[keep]]).reshape(-1, 3)
    for k in parts:
        sel = far if k.startswith(("01", "02")) else slice(None)
        c = sdist(k, Q[sel]).min() - HALF
        if c < worst[k][0]:
            worst[k] = (c, tag)
print("Khe ho nho nhat tam (da tru nua be day 1 mm) - chi tiet:")
for k, (c, tag) in worst.items():
    print(f"  {k:18s} {c:6.2f} mm  tai {tag}")
# goc ban le tai vi tri cho va toan hanh trinh: chan mot chieu CI >= 5, CC >= 8
t1 = np.degrees(T[:n + 1, 1]); ph = np.degrees(st["phi"][:n + 1]); s = T[:n + 1, 0]
m = s >= 3
print(f"Tu s = 3: t1 nho nhat {t1[m].min():.1f}° (chan 5°), phi nho nhat {ph[m].min():.1f}° (chan 8°)")
print(f"t1 = 5° tai s = {np.interp(5, t1, s):.1f}; phi = 8° tai s = {np.interp(8, ph, s):.1f}")
# cap
RYc = 20.0; worst_c = {k: 9e9 for k in parts}
for i in range(0, n + 1, 5):
    E = st["P"]["E"][i]
    for br, xc, sg in ((lc.path_plus(E)[0], -1.75, 1), (lc.path_minus(E)[0], 1.75, -1)):
        pts = []
        for a, b in ((br[0], br[1]), (br[2], br[3])):
            t = np.linspace(0, 1, 120)[:, None]; pts.append(a + t * (b - a))
        q = np.vstack(pts); Q = np.c_[np.full(len(q), xc), q]
        ok = (np.hypot(q[:, 0] - sg * RYc, q[:, 1] - 30) > 5.5) & (np.hypot(q[:, 0], q[:, 1] - 44.5) > 10.6) & (np.hypot(q[:, 0] - E[1] * sg, q[:, 1] - E[2]) > 2)
        for k in parts:
            c = sdist(k, Q[ok]).min() - 0.25
            worst_c[k] = min(worst_c[k], c)
print("Khe ho nho nhat cap (Ø0,5) - chi tiet:", {k: round(v, 2) for k, v in worst_c.items()})
