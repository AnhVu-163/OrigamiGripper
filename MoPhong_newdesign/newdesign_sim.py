"""
Mo phong gap cung (rigid origami) cho mau "Tien do/new design.svg".

Mau nay la bien the cua v6 (Kan 2019 voi tam giac deu canh s = 23 mm):
  - nep ngang P4-O-P4' -> tam chu nhat giua C-I-I'-C' (rong 2g = 8.95 mm), NGAM (gan de)
  - nep doc P1-P2      -> dai D-E-F-G rong 2g
  - tam giac P4-P1-P4' -> hinh thang C-D-G-I
  - ngon tay           -> luc giac C-B-L-L'-B'-C', ban le doc C-C' voi tam giua
Toa do (mm), goc O = tam mau, x doc ngon tay, y ngang (SVG lat truc y).

Dong hoc (1/4 mo hinh, doi xung qua truc x va truc y):
  theta1 : hinh thang CDGI quay quanh C-I
  theta2 : dai DEFG gap nguoc lai so voi hinh thang (quanh D-G)
  phi    : ngon tay quay xuong quanh truc C-C'
  A      : dinh chung cua 3 tam giac ABC, ACD, ADE
  Rang buoc: |AB| = |AC| = |AD| = |AE| = s  -> 4 phuong trinh, 6 an
  => co cau 2 bac tu do (theta1, theta2), goc ngon tay phi XAC DINH theo chung.
Dau vao: day cap noi trung diem canh E-F (va doi xung) toi con lan R phia tren tam.
Tua tinh: voi moi do rut cap, chon (theta1, theta2) co nang luong gap nho nhat
  (moi nep la lo xo xoay cung do cung, trang thai nghi = phang).
Mode I : spacer chan ngon tay quay xuong (phi >= 0).
Mode II: khong spacer, ngon tay lech len (phi <= 0).

Chay: python newdesign_sim.py
"""
import numpy as np
from scipy.optimize import minimize, fsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

# ------------------------------------------------------------------ hinh hoc (doc tu new design.svg)
S = 23.0                       # canh tam giac deu
G = 4.475                      # nua be rong dai / tam giua (8.95 / 2)
HS = S * np.sqrt(3) / 2        # chieu cao tam giac deu (19.92)
Q0 = {                         # 1/4 tren-trai (x < 0, y > 0), trang thai phang
    "C": [-G - HS, G, 0], "B": [-G - 2 * HS, G + S / 2, 0], "A": [-G - HS, G + S, 0],
    "D": [-G, G + S / 2, 0], "E": [-G, G + 3 * S / 2, 0], "L": [-77.72, 7.02, 0],
}
Q0 = {k: np.array(v, float) for k, v in Q0.items()}
ROLLER = np.array([0.0, 0.0, 60.0])     # con lan servo phia tren tam (mm) - tu chon
THETA0 = np.radians(3)                  # tu the ban dau gap nhe (khoi tao nhanh)
EPS = 1e-4                              # dieu chinh nho: di theo nhanh lien tuc


def rot_y_axis(p, ang):
    """Quay quanh truc y (nam ngang) cach goc y = G: dung cho hinh thang (theta1)."""
    dy = p[1] - G
    return np.array([p[0], G + dy * np.cos(ang), dy * np.sin(ang)])


def finger(p, phi):
    """Quay diem ngon tay xuong quanh truc C-C' (x = C_x, song song truc y)."""
    dx = p[0] - Q0["C"][0]
    return np.array([Q0["C"][0] + dx * np.cos(phi), p[1], dx * np.sin(phi)])


def quarter(q):
    t1, t2, phi = q[:3]
    D = rot_y_axis(Q0["D"], t1)
    E = D + S * np.array([0, np.cos(t1 - t2), np.sin(t1 - t2)])
    return dict(C=Q0["C"], D=D, E=E, A=np.array(q[3:6]),
                B=finger(Q0["B"], phi), L=finger(Q0["L"], phi))


def closure(q):
    """|AB|, |AC|, |AD|, |AE| - s = 0."""
    P = quarter(q)
    return np.array([np.linalg.norm(P["A"] - P[k]) - S for k in "BCDE"])


# ------------------------------------------------------------------ toan bo mau
def key(n, sx, sy):
    return (n, sx, sy)


def nodes(P):
    X = {}
    for sx in (1, -1):
        for sy in (1, -1):
            for n, p in P.items():
                X[key(n, sx, sy)] = p * np.array([sx, sy, 1])
    return X


FACES = [[key("C", 1, 1), key("C", -1, 1), key("C", -1, -1), key("C", 1, -1)]]     # tam giua (ngam)
for sy in (1, -1):
    FACES += [[key("C", 1, sy), key("D", 1, sy), key("D", -1, sy), key("C", -1, sy)],   # hinh thang
              [key("D", 1, sy), key("E", 1, sy), key("E", -1, sy), key("D", -1, sy)]]   # dai
    for sx in (1, -1):
        FACES += [[key("A", sx, sy), key("B", sx, sy), key("C", sx, sy)],
                  [key("A", sx, sy), key("C", sx, sy), key("D", sx, sy)],
                  [key("A", sx, sy), key("D", sx, sy), key("E", sx, sy)]]
for sx in (1, -1):
    FACES += [[key("C", sx, 1), key("B", sx, 1), key("L", sx, 1),
               key("L", sx, -1), key("B", sx, -1), key("C", sx, -1)]]                  # ngon tay

EDGES, CREASES = {}, []
for fi, f in enumerate(FACES):
    for i in range(len(f)):
        e = tuple(sorted((f[i], f[(i + 1) % len(f)])))
        EDGES.setdefault(e, []).append(fi)
CREASES = [(e, fs) for e, fs in EDGES.items() if len(fs) == 2]


def normal(X, f):
    P = np.array([X[k] for k in f])
    n = np.zeros(3)
    for i in range(len(P)):                    # Newell
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    return n / np.linalg.norm(n)


X0 = nodes(Q0)
SIGN = [np.sign(normal(X0, f)[2]) for f in FACES]   # dinh huong phap tuyen ban dau (+z)


def fold_angles(q):
    X = nodes(quarter(q))
    N = [SIGN[i] * normal(X, f) for i, f in enumerate(FACES)]
    return np.array([np.arccos(np.clip(N[a] @ N[b], -1, 1)) for _, (a, b) in CREASES])


def energy(q):
    X = nodes(quarter(q))
    N = [SIGN[i] * normal(X, f) for i, f in enumerate(FACES)]
    return sum(1 - N[a] @ N[b] for _, (a, b) in CREASES)


def cable(q):
    E = quarter(q)["E"]
    M = np.array([0.0, E[1], E[2]])            # trung diem canh E-F
    return 2 * np.linalg.norm(M - ROLLER)


def planarity(q):
    """Kiem tra: do lech khoi mat phang cua cac tam >= 4 dinh (mm)."""
    X = nodes(quarter(q)); err = 0
    for f in FACES:
        P = np.array([X[k] for k in f])
        if len(P) > 3:
            c = P.mean(0); n = np.linalg.svd(P - c)[2][-1]
            err = max(err, np.abs((P - c) @ n).max())
    return err


# ------------------------------------------------------------------ mo phong
def start(mode):
    """Tu the ban dau gap nhe theta1 = theta2 = THETA0, chon nhanh theo mode."""
    sgn = 1 if mode == 1 else -1
    guess = [sgn * 0.2, *Q0["A"][:2], -sgn * 1.0]
    sol = fsolve(lambda v: closure([THETA0, THETA0, *v]), guess)
    return np.array([THETA0, THETA0, *sol])


def run(mode, s_max=30.0, steps=120, phi_stop=np.radians(90)):
    q = start(mode)
    Lc0 = cable(q)
    hist, S_in = [q.copy()], [0.0]
    bnd = [(-np.pi / 2, np.pi / 2), (-np.pi, np.pi), (0, np.pi) if mode == 1 else (-np.pi, 0),
           (None, None), (None, None), (None, None)]
    for s in np.linspace(0, s_max, steps + 1)[1:]:
        qp = q.copy()
        cons = [{"type": "eq", "fun": closure},
                {"type": "eq", "fun": lambda v, s=s: cable(v) - (Lc0 - s)}]
        r = minimize(lambda v: energy(v) + EPS * np.sum((v - qp) ** 2), qp, method="SLSQP",
                     bounds=bnd, constraints=cons, options=dict(ftol=1e-12, maxiter=500))
        if not r.success or np.abs(closure(r.x)).max() > 1e-3:
            print(f"  Mode {mode}: dung o s = {s:.2f} mm ({r.message})"); break
        q = r.x
        hist.append(q.copy()); S_in.append(s)
        if abs(q[2]) >= phi_stop:
            break
    return np.array(hist), np.array(S_in)


def tip_gap(q):
    X = nodes(quarter(q))
    return abs(X[key("L", 1, 1)][0] - X[key("L", -1, 1)][0])


# ------------------------------------------------------------------ ve
LABELS = ["A", "B", "C", "D", "E", "L"]


def segs(q):
    X = nodes(quarter(q))
    return [(X[a], X[b]) for (a, b) in EDGES]


def draw3d(ax, q, color, title=""):
    for p, r in segs(np.r_[0, 0, 0, Q0["A"]]):
        ax.plot(*zip(p, r), color="0.65", ls="--", lw=0.8)
    for p, r in segs(q):
        ax.plot(*zip(p, r), color=color, lw=2.2)
    ax.scatter(0, 0, 0, color="k", s=12)
    ax.set_title(title); ax.set_box_aspect((2, 1.2, 1.4)); ax.set_axis_off()
    ax.set_xlim(-80, 80); ax.set_ylim(-48, 48); ax.set_zlim(-70, 40)
    ax.view_init(elev=22, azim=-55)


def draw2d(ax, q, i, j, names, title, xl, yl):
    for p, r in segs(q):
        ax.plot([p[i], r[i]], [p[j], r[j]], color="tab:orange", lw=2)
    P = quarter(q)
    for nm in names:
        ax.annotate(nm, (P[nm][i], P[nm][j]), xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="0.6", ls="--"); ax.set_aspect("equal")
    ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)


if __name__ == "__main__":
    print("So nep: %d, so tam: %d" % (len(CREASES), len(FACES)))
    H1, S1 = run(1)
    H2, S2 = run(2)
    print("Do lech mat phang lon nhat: Mode I %.1e, Mode II %.1e mm"
          % (max(planarity(q) for q in H1), max(planarity(q) for q in H2)))
    print("Sai so chieu dai canh lon nhat: Mode I %.1e, Mode II %.1e mm"
          % (max(np.abs(closure(q)).max() for q in H1), max(np.abs(closure(q)).max() for q in H2)))

    def io(H, Sin):
        gap = np.array([tip_gap(q) for q in H])
        return Sin, gap[0] - gap
    xin, yout = io(H1, S1)
    k, b = np.polyfit(xin, yout, 1)
    r2 = 1 - np.sum((yout - (k * xin + b)) ** 2) / np.sum((yout - yout.mean()) ** 2)
    q = H1[-1]
    print("Mode I: rut cap %.1f mm -> khe dau ngon %.1f -> %.1f mm, goc ngon tay %.0f deg"
          % (xin[-1], tip_gap(H1[0]), tip_gap(q), np.degrees(q[2])))
    print("        theta1 = %.0f deg, theta2 = %.0f deg; he so khuech dai = %.2f (R^2 = %.3f)"
          % (np.degrees(q[0]), np.degrees(q[1]), k, r2))
    q2 = H2[-1]
    print("Mode II: rut cap %.1f mm -> goc ngon tay %.0f deg, khe dau ngon %.1f mm"
          % (S2[-1], np.degrees(q2[2]), tip_gap(q2)))

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(2, 3, 1)
    for p, r in segs(np.r_[0, 0, 0, Q0["A"]]):
        ax.plot([p[0], r[0]], [p[1], r[1]], "k", lw=1.5)
    for nm in LABELS:
        ax.annotate(nm, Q0[nm][:2], xytext=(3, 3), textcoords="offset points")
    ax.annotate("O", (0, 0), xytext=(3, 3), textcoords="offset points"); ax.plot(0, 0, "k.")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) Crease pattern (new design)")

    draw2d(fig.add_subplot(2, 3, 2), H1[-1], 0, 2, ["A", "C", "D", "E", "L"],
           "(b) Mode I - mat xOz", "x (mm)", "z (mm)")
    draw2d(fig.add_subplot(2, 3, 3), H1[-1], 1, 2, ["A", "B", "C", "D", "E"],
           "(c) Mode I - mat yOz", "y (mm)", "z (mm)")
    draw3d(fig.add_subplot(2, 3, 4, projection="3d"), H1[-1], "tab:orange", "(d) Mode I (co spacer, phi >= 0)")
    draw3d(fig.add_subplot(2, 3, 5, projection="3d"), H2[-1], "tab:blue", "(e) Mode II (khong spacer)")

    ax = fig.add_subplot(2, 3, 6)
    ax.plot(xin, yout, "s-", ms=3, color="0.3", label="Mo phong Mode I")
    ax.plot(xin, k * xin + b, "r-", label=f"y = {k:.2f}x {b:+.2f}  (R2 = {r2:.3f})")
    ax.plot(*io(H2, S2), "--", color="tab:blue", label="Mode II")
    ax.set_xlabel("Input displacement - do rut cap (mm)")
    ax.set_ylabel("Output displacement - khe dau ngon (mm)")
    ax.grid(alpha=.3); ax.legend(); ax.set_title("Quan he vao/ra")
    fig.tight_layout(); fig.savefig("newdesign_overview.png", dpi=130)

    # goc gap theo dau vao
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, lb in enumerate(["theta1 (hinh thang)", "theta2 (dai)", "phi (ngon tay)"]):
        ax.plot(S1, np.degrees(H1[:, i]), label=lb)
    ax.set_xlabel("Do rut cap (mm)"); ax.set_ylabel("Goc (deg)"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Mode I - cac goc gap theo dau vao")
    fig.tight_layout(); fig.savefig("newdesign_angles.png", dpi=130)

    fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(projection="3d")
    cmap = plt.get_cmap("viridis")
    for n in range(0, len(H1), max(1, len(H1) // 12)):
        for p, r in segs(H1[n]):
            if p[0] <= 0 and r[0] <= 0:
                ax.plot(*zip(p, r), color=cmap(n / len(H1)), lw=1.3)
    ax.set_box_aspect((1.2, 1.2, 1.2)); ax.view_init(elev=15, azim=-70)
    ax.set_title("Qua trinh chuyen tu the (nua trai)")
    fig.savefig("newdesign_pose_transition.png", dpi=130)

    for H, Sin, c, fn, t in ((H1, S1, "tab:orange", "newdesign_mode1.gif", "Mode I"),
                             (H2, S2, "tab:blue", "newdesign_mode2.gif", "Mode II")):
        f = plt.figure(figsize=(6, 4.5)); a3 = f.add_subplot(projection="3d")
        def upd(n):
            a3.cla(); draw3d(a3, H[n], c, f"{t}   rut cap = {Sin[n]:.1f} mm")
        animation.FuncAnimation(f, upd, frames=range(0, len(H), 2)).save(fn, writer="pillow", fps=12)
        plt.close(f)
    print("Da luu: newdesign_overview.png, newdesign_angles.png, newdesign_pose_transition.png, "
          "newdesign_mode1.gif, newdesign_mode2.gif")
