"""Luc kep that: dau ngon bi vat rong w chan, tang luc cap T, tim luc kep F.
Can bang trong khong gian 2 bac tu do q = (t1, psi):
    dE/dq + T * dLc/dq ... viet theo s = do rut cap, g = khe:  grad E = T grad s + F grad g
(F > 0: vat day ngon ra). Don vi: T, F theo k/mm (k = do cung xoay 1 nep, N.mm/rad).
"""
import numpy as np
import core


def fields_b(p, t1, psi, kscale=None):
    """[E, s, g] cho mang t1, psi; None neu co diem khong hop le."""
    P, phi, ok = core.pose(p, t1, psi)
    if not ok.all() or (phi <= 0).any():
        return None
    E = core.energy(core.folds(P, t1, psi, phi), kscale)
    Ey, Ez = P["E"][:, 1], P["E"][:, 2]
    s = 2 * np.hypot(p["gy"] + 3 * p["b"], p["H"]) - 2 * np.hypot(Ey, p["H"] - Ez)
    g = 2 * (p["gx"] + p["a"] + (p["a"] + p["lf"]) * np.cos(phi))
    return np.c_[E, s, g]


def fields(p, q, kscale=None):
    r = fields_b(p, np.array([q[0]]), np.array([q[1]]), kscale)
    return None if r is None else r[0]


def grads(p, q, kscale=None, h=1e-5):
    r = fields_b(p, q[0] + np.array([h, -h, 0, 0]), q[1] + np.array([0, 0, h, -h]), kscale)
    if r is None:
        return None
    return (r[0] - r[1]) / (2 * h), (r[2] - r[3]) / (2 * h)     # moi cai: d[E,s,g]/dq_i


def TF(p, q, kscale=None):
    G = grads(p, q, kscale)
    if G is None:
        return None
    M = np.array([[G[0][1], G[0][2]], [G[1][1], G[1][2]]])      # [ds gdg] theo q
    r = np.array([G[0][0], G[1][0]])
    if abs(np.linalg.det(M)) < 1e-12:
        return None
    T, F = np.linalg.solve(M, r)
    return T, F, G


def grip_curve(p, w, Tree, kscale=None, Tmax=6.0, dq=np.radians(0.25), nmax=1500):
    """Tree = quy dao tu do (core.trace). Tra ve mang (T, F, s, t1, psi)."""
    s, t1, psi, phi, gap, _ = Tree.T
    i = np.argmin(np.abs(gap - w))
    if abs(gap[i] - w) > 3:
        return np.zeros((0, 5))
    q = np.array([t1[i], psi[i]])
    out = []
    for _ in range(nmax):
        for _n in range(6):                                   # hieu chinh ve g = w
            G = grads(p, q, kscale)
            f = None if G is None else fields(p, q, kscale)
            if f is None:
                return np.array(out) if out else np.zeros((0, 5))
            gg = np.array([G[0][2], G[1][2]])
            e = f[2] - w
            if abs(e) < 1e-6:
                break
            q = q - e * gg / (gg @ gg)
        r = TF(p, q, kscale)
        if r is None:
            break
        T, F, G = r
        f = fields(p, q, kscale)
        out.append((T, F, f[1], q[0], q[1]))
        if T > Tmax or F < -1e-3 and len(out) > 5:
            break
        gg = np.array([G[0][2], G[1][2]]); gs = np.array([G[0][1], G[1][1]])
        tan = np.array([-gg[1], gg[0]]); tan /= np.linalg.norm(tan)
        if tan @ gs < 0:
            tan = -tan
        q = q + dq * tan
    return np.array(out) if out else np.zeros((0, 5))


if __name__ == "__main__":
    p = core.BASE
    T = core.trace(p)
    for w in (15, 30, 45, 60):
        c = grip_curve(p, w, T)
        print("w", w, "n", len(c))
        if len(c):
            for j in np.unique(np.linspace(0, len(c) - 1, 8).astype(int)):
                print("   T %.3f F %.3f s %.2f t1 %.1f psi %.1f" % (c[j, 0], c[j, 1], c[j, 2], np.degrees(c[j, 3]), np.degrees(c[j, 4])))
