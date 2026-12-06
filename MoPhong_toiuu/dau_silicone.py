"""Dem silicone tren dot ngoai: mo hinh nen dan hoi Winkler 3D + nang luong gap origami.
W(s) = min_t1 [k*E + U_dem]; luc cap T = dW/ds. python dau_silicone.py"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from multiprocessing import Pool
import core, embrace as em, finalize_embrace as fe

p = json.load(open("embrace_gon.json"))["p"]; em.setp(p)
KH, TG, RD = 5.0, 10.0, 10.0          # k N.mm/rad, luc cap dich N, ban kinh tang
L0 = 2 * np.hypot(p["gy"] + 3 * p["b"] - p["yg"], p["H"])
STOP = np.radians([5.0, 8.0, 2.5])    # goc chan o vi tri cho
XI0, LO, RND = 2.0, 3.0, 6.0          # lui khoi nep, nho qua dau tam, doan bo tron
yB, lf, wt = p["gy"] + p["b"], p["lf"], p["wt"]
xiX = p["lx"] * np.cos(p["gam"]); yX = yB + p["lx"] * np.sin(p["gam"])


def pad_grid(t, nx=48, ny=16, margin=1.0):
    xe = lf + LO
    xi = XI0 + (np.arange(nx) + .5) / nx * (xe - XI0)
    w = np.where(xi < lf, yX + (wt - yX) * (xi - xiX) / (lf - xiX), wt) - margin
    t0, t1_ = t if isinstance(t, (tuple, list)) else (t, t)   # nem: t0 tai goc, t1_ tai dau tam
    th = (t0 + (t1_ - t0) * xi / lf) * np.where(xi > xe - RND, np.sqrt(np.maximum(1 - ((xi - xe + RND) / RND) ** 2, .02)), 1.0)
    eta = w[:, None] * (np.arange(ny) + .5)[None] / ny
    dA = ((xe - XI0) / nx * w / ny)[:, None] * np.ones(ny)
    return xi[:, None] * np.ones(ny), eta, th[:, None] * np.ones(ny), dA


def cyl(D, zc): return lambda q: np.hypot(q[..., 0], q[..., 2] - zc) - D / 2
def sph(D, zc): return lambda q: np.sqrt(q[..., 0] ** 2 + q[..., 1] ** 2 + (q[..., 2] - zc) ** 2) - D / 2


def box(hx, hy, hz, zc, rot=0.0):
    c, s_ = np.cos(rot), np.sin(rot)
    def f(q):
        x = c * q[..., 0] + s_ * (q[..., 2] - zc); z = -s_ * q[..., 0] + c * (q[..., 2] - zc)
        d = np.stack((np.abs(x) - hx, np.abs(q[..., 1]) - hy, np.abs(z) - hz), -1)
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
    return f


def top(R): return min(-(R + 1), -30.0)
OBJ = {}
for D in (20, 30, 40, 50, 60, 70, 80):
    OBJ[f"tru D{D}"] = cyl(D, top(D / 2))
for D in (30, 40, 50, 60, 70):
    OBJ[f"cau D{D}"] = sph(D, top(D / 2))
OBJ["lang tru vuong 50"] = box(25, 60, 25, -26)
OBJ["lang tru xoay 45"] = box(21, 60, 21, -31, np.pi / 4)
OBJ["hop 30"] = box(15, 15, 15, -30)
OBJ["tam mong 3"] = box(1.5, 30, 20, -30)


def evalq(t1, s, sdf, g, Ec):
    xi, eta, th, dA = g
    ps = core.psi_from_cable(p, t1, (L0 - s) / 2)[0]
    st = em.state(p, t1, ps)
    the = st["th"]
    B = st["P"]["B"]
    uD = np.c_[-np.cos(the), 0 * the, -np.sin(the)]
    nI = np.c_[np.sin(the), 0 * the, -np.cos(the)]
    base = np.c_[B[:, 0], 0 * the, B[:, 2]]
    q = base[:, None, None] + xi[None, ..., None] * uD[:, None, None] + th[None, ..., None] * nI[:, None, None]
    q = q + eta[None, ..., None] * np.array([0, 1., 0])
    d = np.minimum(sdf(q), -q[..., 0])              # vat + mat doi xung x=0 (2 dem ep nhau)
    de = np.maximum(-d, 0)
    pr = Ec * de / th[None] + 60 * Ec * np.maximum(de - .8 * th[None], 0) / th[None]
    U = 4 * (.5 * pr * de * dA[None]).sum((1, 2))   # 2 ngon, 2 nua y
    W = KH * st["E"] + U
    stop = (t1 >= STOP[0]) & (st["phi"] >= STOP[1]) & (st["th"] - st["phi"] >= STOP[2])   # chan mot chieu CI, CC, BB
    W = np.where(st["ok"] & stop, W, np.inf)
    return W, st, pr, de, the, ps


def grasp(args):
    name, E, t = args
    sdf = OBJ[name]; g = pad_grid(t); Ec = E * 4 / 3
    Tf = fe.trace(p); em.setp(p)
    s = 3.0; tc = np.interp(s, Tf[:, 0], Tf[:, 1]); ds0 = .25
    hist = []; touched = False; res = None
    while s < 62:
        tt = tc + np.radians(np.linspace(-3, 3, 25))
        W = evalq(tt, s, sdf, g, Ec)[0]
        c = tt[np.argmin(W)]
        tt = c + np.radians(np.linspace(-.6, .6, 13))
        W = evalq(tt, s, sdf, g, Ec)[0]
        i = int(np.argmin(W))
        if not np.isfinite(W[i]):
            break
        tc = tt[i]
        if 0 < i < 12 and np.isfinite(W[i - 1:i + 2]).all():
            den = W[i - 1] - 2 * W[i] + W[i + 1]
            if den > 0:
                tc = tt[i] + .5 * (W[i - 1] - W[i + 1]) / den * (tt[1] - tt[0])
        Wm, st, pr, de, the, ps = evalq(np.array([tc]), s, sdf, g, Ec)
        hist.append((s, Wm[0]))
        cont = (de > 1e-6).any()
        if cont and not touched:
            touched = True; s_touch = s
        h = .004                                    # dinh ly bao: T = dW/ds tai t1 co dinh
        one = np.array([tc])
        Tn = (evalq(one, s + h, sdf, g, Ec)[0][0] - evalq(one, s - h, sdf, g, Ec)[0][0]) / (2 * h)
        if cont and np.isfinite(Tn) and Tn >= TG:
            xi, eta, th, dA = g
            f = 2 * (pr[0] * dA).sum()              # 1 ngon
            area = 2 * (dA * (de[0] > 1e-6)).sum()
            hit = de[0] > 1e-6
            th_d = the[0]
            B = st["P"]["B"][0]
            # diem kiem tra dot goc + tam K, cung nua ngon
            P1 = {k: st["P"][k][0] for k in "ABC"}
            X = em.Xpt(st["P"], st["th"])[0]
            u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
            m = u + v <= 1
            pts = np.vstack([(P1["B"] + u[m, None] * (P1["A"] - P1["B"]) + v[m, None] * (X - P1["B"])),
                             (P1["C"] + u[m, None] * (P1["B"] - P1["C"]) + v[m, None] * (P1["A"] - P1["C"]))])
            yy = np.linspace(0, yB, 8)
            c0 = np.array([P1["C"][0], 0, 0]); b0 = np.array([B[0], 0, B[2]])
            pts = np.vstack([pts] + [c0 + a * (b0 - c0) + np.array([0, y, 0]) for a in np.linspace(0, 1, 9) for y in yy])
            res = dict(name=name, E=E, t=t, ok=True, ang=s / 2 / RD * 180 / np.pi, ang0=s_touch / 2 / RD * 180 / np.pi, f=f, A=area,
                       dmax=float(de.max()), bottom=bool((de[0] > .8 * th).any()), thD=float(np.degrees(th_d)), xi_lo=float(xi[hit].min()), xi_hi=float(xi[hit].max()),
                       tilt=float(np.degrees(np.arctan2((t[1] - t[0]) / lf, 1))) if isinstance(t, (tuple, list)) else 0.0,  rigid=float(sdf(pts).min()), s=s, t1=float(tc), psi=float(ps[0]))
            break
        s += ds0 if not touched else (.004 if E > 5 else .03)
    if res is None:
        res = dict(name=name, E=E, t=t, ok=False, s=s, touched=touched)
    return res


def hold(r, mu):
    """Uoc luc giu theo phuong keo roi vat: 2 ngon, phan moc + ma sat."""
    a = np.radians(r["thD"] + r["tilt"])
    return 2 * r["f"] * (-np.cos(a) + mu * np.sin(a))


if __name__ == "__main__":
    V = {"phang8": 8.0, "phang5": 5.0, "nem4-9": (4.0, 9.0), "nem3-10": (3.0, 10.0)}
    jobs = [(n, .3, t) for n in OBJ for t in V.values()] + [(n, .1, (4.0, 9.0)) for n in OBJ] + [(n, .6, (4.0, 9.0)) for n in OBJ] + [(n, 50., (4.0, 9.0)) for n in OBJ]
    with Pool(6) as P:
        R = P.map(grasp, jobs, chunksize=1)
    json.dump(R, open("dau_silicone.json", "w"), indent=0)
    for r in R:
        if not r["ok"]:
            print(r["name"], r["E"], r["t"], "KHONG DAT", r["s"], r["touched"]); continue
        print(f"{r['name']:18s} E{r['E']:<4} t{str(r['t']):11s} {r['ang0']:.0f}->{r['ang']:.0f} f {r['f']:.2f} A {r['A']:.0f} d {r['dmax']:.2f} xi {r['xi_lo']:.0f}-{r['xi_hi']:.0f} th {r['thD']:.0f}+{r['tilt']:.0f} giu mu1 {hold(r,1):.1f} mu.3 {hold(r,.3):.1f} sdf {r['rigid']:.1f} {'DAY' if r['bottom'] else ''}")
