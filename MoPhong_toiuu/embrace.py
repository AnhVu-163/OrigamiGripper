"""Ngon 2 dot om vat: dinh B thanh dinh bac 4 nho tam lien ket K (tam giac B-A-X).
Them tham so: gam (goc canh B-X so voi truc ngon), lx (dai B-X). lf = chieu dai dot ngoai.
  rho : goc dot ngoai cong vao so voi dot goc, theta = phi + rho.
  Rang buoc cau: goc giua truc BA va truc BX bang goc phang cua tam K.
"""
import numpy as np
import core, evalgrip

G = dict(gam=np.radians(80), lx=15.0, a=20.0, b=11.5)
KS = None                # he so do cung tung nep (kiem tra do ben)
_folds0 = core.folds
core.MULT.update(AB=4, BX=4, BB=2)


def setp(p):
    G.update(gam=p["gam"], lx=p["lx"], a=p["a"], b=p["b"])


def rho_of(P, phi):
    a, b, gam = G["a"], G["b"], G["gam"]
    l = np.hypot(a, b)
    e = (P["A"] - P["B"]) / l
    ck = (-a * np.cos(gam) + b * np.sin(gam)) / l
    R = np.hypot(e[:, 0], e[:, 2])
    rhs = -(ck - e[:, 1] * np.sin(gam)) / np.cos(gam) / np.maximum(R, 1e-12)
    ok = np.abs(rhs) <= 1
    return np.arctan2(e[:, 2], e[:, 0]) + np.arccos(np.clip(rhs, -1, 1)) - phi, ok


def Xpt(P, theta):
    gam, lx = G["gam"], G["lx"]
    uD = np.c_[-np.cos(theta), np.zeros_like(theta), -np.sin(theta)]
    return P["B"] + lx * (np.cos(gam) * uD + np.sin(gam) * np.array([0, 1.0, 0]))


def folds2(P, t1, psi, phi):
    F = _folds0(P, t1, psi, phi)
    rho, ok = rho_of(P, phi)
    th = phi + rho
    X = Xpt(P, th)
    u = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    A, B, C = P["A"], P["B"], P["C"]
    nT = u(np.cross(B - A, C - A))
    nK = u(np.cross(A - B, X - B))
    nD = np.c_[-np.sin(th), np.zeros_like(th), np.cos(th)]
    ang = lambda na, nb, e: np.arctan2((np.cross(na, nb) * u(e)).sum(1), (na * nb).sum(1))
    F["AB"] = ang(nT, nK, A - B)
    F["BX"] = ang(nK, nD, X - B)
    F["BB"] = np.where(ok, rho, 10.0)
    return F


core.folds = folds2


def state(p, t1, psi):
    """Tra ve dict: E, s, phi, theta, ok, P."""
    P, phi, ok = core.pose(p, t1, psi)
    rho, ok2 = rho_of(P, phi)
    F = folds2(P, t1, psi, phi)
    E = core.energy(F, KS)
    yg = p.get("yg", 0.0)
    s = 2 * np.hypot(p["gy"] + 3 * p["b"] - yg, p["H"]) - 2 * np.hypot(P["E"][:, 1] - yg, p["H"] - P["E"][:, 2])
    fold = max(np.abs(v).max() for k, v in F.items())
    return dict(E=E, s=s, phi=phi, th=phi + rho, ok=ok & ok2 & (phi > 0) & (rho > -1e-6), P=P, fold=fold)


def chain(p, phi, th):
    cx = p["gx"] + p["a"]
    Hh = np.c_[np.full_like(phi, cx), np.zeros_like(phi)]
    Bp = Hh + p["a"] * np.c_[np.cos(phi), -np.sin(phi)]
    Tp = Bp + p["lf"] * np.c_[np.cos(th), -np.sin(th)]
    return Hh, Bp, Tp


def seg_d(c, p0, p1):
    d = p1 - p0
    t = np.clip(((c - p0) * d).sum(1) / (d * d).sum(1), 0, 1)
    q = p0 + t[:, None] * d
    return np.linalg.norm(q - c, axis=1), q


def dists(p, st, c):
    Hh, Bp, Tp = chain(p, st["phi"], st["th"])
    d1, q1 = seg_d(c, Hh, Bp)
    d2, q2 = seg_d(c, Bp, Tp)
    return d1, d2, q1, q2


def grads(p, q, c, h=1e-5):
    st = state(p, q[0] + np.array([h, -h, 0, 0]), q[1] + np.array([0, 0, h, -h]))
    if not st["ok"].all():
        return None
    d1, d2, _, _ = dists(p, st, c)
    v = np.c_[st["E"], st["s"], d1, d2]
    return (v[0] - v[1]) / (2 * h), (v[2] - v[3]) / (2 * h)


def embrace(p, D, Tfree, clear=1.0, Tmax=2.0, fold_max=np.radians(135), dq=np.radians(0.5)):
    """Mo phong om vat tron duong kinh D. Tra ve dict ket qua."""
    R = D / 2
    c = np.array([0.0, -(R + clear)])
    s, t1, psi = Tfree[:, 0], Tfree[:, 1], Tfree[:, 2]
    st = state(p, t1, psi)
    d1, d2, _, _ = dists(p, st, c)
    hit = np.where((d1 <= R) | (d2 <= R))[0]
    r = dict(D=D, ok=False, why="", wrap=0.0, F1=0.0, F2=0.0)
    if not len(hit):
        r["why"] = "khong cham"; return r
    i = hit[0]
    first = 0 if d1[i] <= d2[i] else 1
    q = np.array([t1[i], psi[i]])
    r["first"] = "goc" if first == 0 else "ngoai"
    r["s1"] = s[i]
    path = []
    prev = None                                            # (q, Tc, Fc) cua buoc truoc, de noi suy khi Tc vuot Tmax
    for _ in range(500):
        for _n in range(5):                                # hieu chinh ve d_first = R
            g = grads(p, q, c)
            if g is None:
                r["why"] = "ra ngoai mien"; r["path"] = path; return r
            gv = np.array([g[0][2 + first], g[1][2 + first]])
            one = state(p, q[:1], q[1:])
            d = dists(p, one, c)[first][0] - R
            if abs(d) < 1e-6:
                break
            q = q - d * gv / (gv @ gv)
        one = state(p, q[:1], q[1:])
        if not one["ok"][0]:
            r["why"] = "khong hop le"; r["path"] = path; return r
        if one["fold"] > fold_max:
            r["why"] = "nep gap qua gioi han"; r["path"] = path; return r
        d1q, d2q, q1, q2 = dists(p, one, c)
        if chain(p, one["phi"], one["th"])[2][0, 0] <= 0.5:
            r["why"] = "hai dau ngon gap nhau"; r["path"] = path; ncontact = -1
            break
        path.append((one["s"][0], q[0], q[1], one["phi"][0], one["th"][0]))
        other = d2q[0] if first == 0 else d1q[0]
        if other <= R + 1e-3:
            ncontact = 2
            break
        gs = np.array([g[0][1], g[1][1]])
        Ms = np.array([[gs[0], gv[0]], [gs[1], gv[1]]])
        if abs(np.linalg.det(Ms)) > 1e-10:                 # 1 diem cham: tim T can bang
            Tc, Fc = np.linalg.solve(Ms, np.array([g[0][0], g[1][0]]))
            if Tc >= Tmax:
                ncontact = 1
                if prev is not None and Tc > prev[1]:      # noi suy ve dung T = Tmax (tranh phu thuoc buoc dq)
                    w = (Tmax - prev[1]) / (Tc - prev[1])
                    q = prev[0] + w * (q - prev[0])
                    Fc = prev[2] + w * (Fc - prev[2])
                    one = state(p, q[:1], q[1:])
                    d1q, d2q, q1, q2 = dists(p, one, c)
                break
            prev = (q.copy(), Tc, Fc)
        tan = np.array([-gv[1], gv[0]]); tan /= np.linalg.norm(tan)
        if tan @ gs < 0:
            tan = -tan
        q = q + dq * tan
    else:
        r["why"] = "khong dong"; r["path"] = path; return r
    r["path"] = path
    r["nc"] = ncontact
    if ncontact == -1:                                    # dung o buoc truoc khi 2 dau ngon cham
        if len(path) < 2:
            return r
        q = np.array(path[-1][1:3]); one = state(p, q[:1], q[1:])
        d1q, d2q, q1, q2 = dists(p, one, c)
    qc = q2[0] if (ncontact == 2 or first == 1) else q1[0]   # diem cham xa nhat tren ngon
    v = qc - c
    ang = np.degrees(np.arctan2(v[0], v[1]))             # 0 = dinh, 180 = day
    r["wrap"] = 2 * abs(ang)
    r["hook"] = bool(qc[1] < c[1])                        # cham duoi tam vat
    Hh, Bp, Tp = chain(p, one["phi"], one["th"])
    r["tip_x"] = float(Tp[0, 0])
    g = grads(p, q, c)
    if g is None:
        r["why"] = "gradient"; return r
    if ncontact == -1:
        F1, F2 = (0.0, 1.0) if first == 1 else (1.0, 0.0)  # bi chan boi ngon doi dien: luc do 2 dau ngon chiu
    elif ncontact == 2:
        M = np.array([[g[0][2], g[0][3]], [g[1][2], g[1][3]]])
        rhs = np.array([g[0][0] - Tmax * g[0][1], g[1][0] - Tmax * g[1][1]])
        if abs(np.linalg.det(M)) < 1e-10:
            r["why"] = "suy bien"; return r
        F1, F2 = np.linalg.solve(M, rhs)
    else:
        F1, F2 = (Fc, 0.0) if first == 0 else (0.0, Fc)
    r.update(F1=float(F1), F2=float(F2), s_end=one["s"][0], q=q.copy(),
             phi=np.degrees(one["phi"][0]), th=np.degrees(one["th"][0]))
    r["ok"] = True
    return r


def mesh(p, P, th, i):
    q = {k: P[k][i] for k in "ABCDE"}
    uD = np.array([-np.cos(th[i]), 0, -np.sin(th[i])])
    q["X"] = Xpt({"B": P["B"][i:i + 1]}, np.array([th[i]]))[0]
    q["L"] = P["B"][i] + p["lf"] * uD + np.array([0, p["wt"] - P["B"][i][1], 0])
    V, idx = [], {}
    for sx in (1, -1):
        for sy in (1, -1):
            for k, v in q.items():
                idx[(k, sx, sy)] = len(V); V.append(v * np.array([sx, sy, 1]))
    K = lambda n, sx=1, sy=1: idx[(n, sx, sy)]
    T, lab = [], []

    def add(poly, name):
        for j in range(1, len(poly) - 1):
            T.append((poly[0], poly[j], poly[j + 1])); lab.append(name)
    add([K("C"), K("C", -1), K("C", -1, -1), K("C", 1, -1)], "center")
    for sy in (1, -1):
        add([K("C", 1, sy), K("D", 1, sy), K("D", -1, sy), K("C", -1, sy)], f"trap{sy}")
        add([K("D", 1, sy), K("E", 1, sy), K("E", -1, sy), K("D", -1, sy)], f"strip{sy}")
        for sx in (1, -1):
            add([K("A", sx, sy), K("B", sx, sy), K("C", sx, sy)], f"ABC{sx}{sy}")
            add([K("A", sx, sy), K("C", sx, sy), K("D", sx, sy)], f"ACD{sx}{sy}")
            add([K("A", sx, sy), K("D", sx, sy), K("E", sx, sy)], f"ADE{sx}{sy}")
            add([K("B", sx, sy), K("A", sx, sy), K("X", sx, sy)], f"K{sx}{sy}")
    for sx in (1, -1):
        add([K("C", sx, 1), K("B", sx, 1), K("B", sx, -1), K("C", sx, -1)], f"prox{sx}")
        add([K("B", sx, 1), K("X", sx, 1), K("L", sx, 1), K("L", sx, -1), K("X", sx, -1), K("B", sx, -1)], f"dist{sx}")
    return np.array(V), np.array(T), lab


if __name__ == "__main__":
    import json
    p = dict(json.load(open("best_sau.json"))["p"], gam=np.radians(80), lx=14.0)
    setp(p)
    T = core.trace(p, stop_gap=-300)
    print("free n", len(T), "s_end %.1f phi_end %.0f" % (T[-1, 0], np.degrees(T[-1, 3])))
    for D in (20, 30, 40, 50, 60, 70):
        r = embrace(p, D, T)
        print(D, {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k not in ("path", "q")})
