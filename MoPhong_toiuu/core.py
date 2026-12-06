"""
Loi dong hoc dang dong cho ho thiet ke "new design" (gap cung, doi xung 2 truc).

Tham so thiet ke p = (gx, gy, a, b, lf, wt, H):
  gx : nua be rong dai D-E-F-G        gy : nua chieu cao tam giua C-I-I'-C'
  a  : be rong module tam giac        b  : nua chieu cao tam giac (|AC| = |DE| = 2b)
  lf : doan ngon tay keo dai sau B    wt : nua be rong dau ngon
  H  : do cao diem dan cap tren tam
Diem phang (1/4 tren-trai), cx = gx + a:
  C(-cx, gy)  D(-gx, gy+b)  E(-gx, gy+3b)  A(-cx, gy+2b)  B(-cx-a, gy+b)  L(-cx-a-lf, wt)
Bien khop: t1 (hinh thang quanh C-I), psi (goc tuyet doi cua dai), phi (ngon tay quanh C-C').
"""
import numpy as np

BASE = dict(gx=4.475, gy=4.475, a=19.9186, b=11.5, lf=33.41, wt=7.02, H=60.0)
NAMES = ("gx", "gy", "a", "b", "lf", "wt", "H")


def flat(p):
    gx, gy, a, b, lf, wt = (p[k] for k in NAMES[:6])
    cx = gx + a
    return dict(C=np.array([-cx, gy, 0.]), D=np.array([-gx, gy + b, 0.]), E=np.array([-gx, gy + 3 * b, 0.]),
                A=np.array([-cx, gy + 2 * b, 0.]), B=np.array([-cx - a, gy + b, 0.]),
                L=np.array([-cx - a - lf, wt, 0.]))


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def pose(p, t1, psi, branch=-1):
    """Tra ve dict toa do (mang n x 3), phi va mat na hop le. branch = -1: A di xuong (Mode I)."""
    t1, psi = np.atleast_1d(t1).astype(float), np.atleast_1d(psi).astype(float)
    gx, gy, a, b, lf = p["gx"], p["gy"], p["a"], p["b"], p["lf"]
    cx, l = gx + a, np.hypot(a, b)
    n = len(t1)
    C = np.tile([-cx, gy, 0.], (n, 1))
    D = np.c_[np.full(n, -gx), gy + b * np.cos(t1), b * np.sin(t1)]
    E = D + 2 * b * np.c_[np.zeros(n), np.cos(psi), np.sin(psi)]
    # A = giao 3 mat cau tam C, D, E (ban kinh 2b, l, l)
    ex = _unit(D - C); dCD = l
    CE = E - C
    i = (ex * CE).sum(1)
    ey_raw = CE - i[:, None] * ex
    j = np.linalg.norm(ey_raw, axis=1)
    ok = j > 1e-9
    ey = ey_raw / np.where(ok, j, 1)[:, None]
    ez = np.cross(ex, ey)
    ez = ez * np.where(ez[:, 2:3] < 0, -1, 1)                 # huong len
    r1, r2, r3 = 2 * b, l, l
    X = (r1 ** 2 - r2 ** 2 + dCD ** 2) / (2 * dCD)
    Y = (r1 ** 2 - r3 ** 2 + i ** 2 + j ** 2 - 2 * i * X) / (2 * np.where(ok, j, 1))
    h2 = r1 ** 2 - X ** 2 - Y ** 2
    ok &= h2 >= -1e-9
    Z = np.sqrt(np.maximum(h2, 0))
    A = C + X * ex + Y[:, None] * ey + branch * Z[:, None] * ez
    # phi tu |A - B| = l
    u, v, w = A[:, 0] + cx, A[:, 1] - gy - b, A[:, 2]
    R = np.hypot(u, w)
    rhs = (b ** 2 - u ** 2 - v ** 2 - w ** 2) / (2 * a * np.maximum(R, 1e-12))
    ok &= np.abs(rhs) <= 1
    phi = np.arctan2(w, u) - branch * np.arccos(np.clip(rhs, -1, 1))
    phi = np.where(phi < -np.pi / 2 - 1e-9, phi + 2 * np.pi, phi)
    c, s = np.cos(phi), np.sin(phi)
    B = np.c_[-cx - a * c, np.full(n, gy + b), -a * s]
    L = np.c_[-cx - (a + lf) * c, np.full(n, p["wt"]), -(a + lf) * s]
    return dict(A=A, B=B, C=C, D=D, E=E, L=L), phi, ok


def folds(P, t1, psi, phi):
    """Goc gap co dau (rad) cua 8 loai nep, cung so lan xuat hien tren mau."""
    n1 = lambda p, q, r: _unit(np.cross(q - p, r - p))
    A, B, C, D, E = (P[k] for k in "ABCDE")
    nABC, nACD, nADE = n1(A, B, C), n1(A, C, D), n1(A, D, E)
    z = np.zeros_like(t1)
    nT = np.c_[z, -np.sin(t1), np.cos(t1)]
    nS = np.c_[z, -np.sin(psi), np.cos(psi)]
    nF = np.c_[-np.sin(phi), z, np.cos(phi)]
    def ang(na, nb, p, q):
        e = _unit(q - p)
        return np.arctan2((np.cross(na, nb) * e).sum(1), (na * nb).sum(1))
    F = dict(AC=ang(nABC, nACD, A, C), AD=ang(nACD, nADE, A, D), CD=ang(nACD, nT, C, D),
             DE=ang(nADE, nS, D, E), BC=ang(nF, nABC, B, C))
    F["CI"], F["DG"], F["CC"] = t1, t1 - psi, phi
    return F


MULT = dict(AC=4, AD=4, CD=4, DE=4, BC=4, CI=2, DG=2, CC=2)


def energy(F, kscale=None):
    k = kscale or {}
    return sum(0.5 * MULT[c] * k.get(c, 1.0) * F[c] ** 2 for c in F)


def psi_from_cable(p, t1, r):
    """2 nghiem psi sao cho khoang cach E -> diem dan cap = r (mat yz, E co x = -gx tinh gan = 0)."""
    gy, b, H = p["gy"], p["b"], p["H"]
    Dy, Dz = gy + b * np.cos(t1), b * np.sin(t1)
    dy, dz = p.get("yg", 0.0) - Dy, H - Dz   # vec D -> R, diem dan cap tai y = yg (0: tren tam)
    d = np.hypot(dy, dz)
    c = (d ** 2 + (2 * b) ** 2 - r ** 2) / (2 * d * 2 * b)
    ok = np.abs(c) <= 1
    base = np.arctan2(dz, dy)
    w = np.arccos(np.clip(c, -1, 1))
    return base - w, base + w, ok


def trace(p, ds=0.25, s_max=80.0, kscale=None, stop_gap=0.0, win=np.radians(4), nwin=33):
    """Duong tua tinh: moi do rut cap s, chon t1 co nang luong gap nho nhat, Mode I. Chi xet t1 > 0: cuc tieu dia phuong, can chan mot chieu (chan_mot_chieu.py)."""
    Lc0 = 2 * np.hypot(p["gy"] + 3 * p["b"] - p.get("yg", 0.0), p["H"])
    t_prev = None
    out = []
    for s in np.arange(ds, s_max + ds, ds):
        r = (Lc0 - s) / 2
        if t_prev is None:
            t1 = np.radians(np.linspace(0.2, 30, 150))
        else:
            t1 = t_prev + np.linspace(-win, win, nwin)
            t1 = t1[(t1 > 1e-3) & (t1 < np.radians(120))]
        best = None
        for root in (0, 1):
            pr = psi_from_cable(p, t1, r)
            psi = pr[root]
            P, phi, ok = pose(p, t1, psi)
            ok = ok & pr[2] & (phi > 0) & (t1 - psi > -1e-6)
            if not ok.any():
                continue
            E = energy(folds(P, t1, psi, phi), kscale)
            E = np.where(ok, E, np.inf)
            i = int(np.argmin(E))
            ti = t1[i]
            if 0 < i < len(t1) - 1 and np.isfinite(E[i - 1]) and np.isfinite(E[i + 1]):
                den = E[i - 1] - 2 * E[i] + E[i + 1]         # noi suy parabol: bo nhieu do buoc luoi
                if den > 0:
                    ti = t1[i] + 0.5 * (E[i - 1] - E[i + 1]) / den * (t1[i + 1] - t1[i])
            pr1 = psi_from_cable(p, np.array([ti]), r)
            P1, ph1, ok1 = pose(p, np.array([ti]), pr1[root])
            if ok1[0] and pr1[2][0] and ph1[0] > 0:
                E1 = energy(folds(P1, np.array([ti]), pr1[root], ph1), kscale)[0]
                cand = (E1, ti, pr1[root][0], ph1[0])
            else:
                cand = (E[i], t1[i], psi[i], phi[i])
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            break
        _, t, ps, ph = best
        if t_prev is not None and abs(ph - out[-1][3]) > np.radians(10):
            break                                        # nhay nhanh -> dung
        gap = 2 * (p["gx"] + p["a"] + (p["a"] + p["lf"]) * np.cos(ph))
        out.append((s, t, ps, ph, gap, best[0]))
        t_prev = t
        if gap <= stop_gap:
            break
    return np.array(out) if out else np.zeros((0, 6))
