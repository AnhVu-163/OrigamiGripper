"""
Tai hien Fig. 2(b-e) va Fig. 3 cua Kan et al. 2019 THEO DUNG PHUONG PHAP CUA TAC GIA
(Section III - Kinematic modelling, phuong trinh (1)-(3)).

Y tuong:
  1. Chi xet 1/4 mo hinh (doi xung qua 2 duong cheo x=0 va y=0).
  2. Dau vao: 2 goc theta1, theta2
        P1' = R(theta1) . P1                 (P1 quay quanh truc x qua O)      (1)
        P2' = P1' + R(theta1 - theta2) . (P2 - P1)                            (2)
  3. P4 ngam co dinh. Tim P3, P5 bang toi uu hoa (3):
        min  sum w_i * (||PiPj|| - l_ij)^2   +  w5*(y5 - l1)^2
        s.t. z5 <= 0   (Mode I - spacer chan ngon tay)
     -> cac canh duoc phep gian nhe (vat lieu TPU dan hoi).
  4. P6 lay tu vat ran P4P5P6P7 (hinh binh hanh, P7 = doi xung cua P5):
        P6 = P5 + P7 - P4
  5. Lay doi xung -> toan bo cau truc; dau ra = do co khe hai dau ngon tay |P6 P6'|.

Mode II: cung dau vao, nhung khong co spacer (bo z5<=0, khoi tao z5>0).

Chay:  python kan2019_paper_method.py                       (Kan 2019: 10 x 20 mm)
       python kan2019_paper_method.py --L1 12.247 --L2 21.213 --tag _v6   (mau v6.svg)
"""
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

L1, L2 = 10.0, 20.0                    # mm (muc IV.A: tam giac co so 10 x 20 mm)
L3 = np.hypot(L1, L2)
W = np.array([1, 1, 1, 1, 1, 1000.0])  # trong so w trong bai bao
EPS = 1e-3                             # dieu chinh nho chon nhanh lien tuc
PHI0 = np.radians(20)                  # goc nghieng ban dau cua ngon tay do spacer (tu chon)



def set_geometry(l1, l2):
    """Dat kich thuoc tam giac co so l1 x l2 (mm) va toa do ban dau 1/4 mo hinh (Fig. 2a)."""
    global L1, L2, L3, P0
    L1, L2 = float(l1), float(l2)
    L3 = np.hypot(L1, L2)
    P0 = {
        "P1": np.array([0, L1, 0.0]),     "P2": np.array([0, 3 * L1, 0.0]),
        "P3": np.array([-L2, 2 * L1, 0.0]), "P4": np.array([-L2, 0, 0.0]),
        "P5": np.array([-2 * L2, L1, 0.0]), "P6": np.array([-3 * L2, 0, 0.0]),
    }


set_geometry(L1, L2)


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def solve_step(th1, th2, guess, mode):
    P1 = Rx(th1) @ P0["P1"]                                    # (1)
    P2 = P1 + Rx(th1 - th2) @ (P0["P2"] - P0["P1"])            # (2)
    P4 = P0["P4"]

    def F(q):                                                  # (3)
        P3, P5 = q[:3], q[3:]
        r = np.array([np.linalg.norm(P3 - P2) - L3,
                      np.linalg.norm(P3 - P1) - L3,
                      np.linalg.norm(P3 - P4) - 2 * L1,
                      np.linalg.norm(P5 - P3) - L3,
                      np.linalg.norm(P5 - P4) - L3,
                      P5[1] - L1])
        # eps*||q - q_prev||^2: di theo nhanh lien tuc (tuong duong Newton tu nghiem buoc truoc)
        return np.sum(W * r ** 2) + EPS * np.sum((q - guess) ** 2)

    cons = [{"type": "ineq", "fun": lambda q: -q[5]}] if mode == 1 else \
           [{"type": "ineq", "fun": lambda q: q[5]}]
    res = minimize(F, guess, method="SLSQP", constraints=cons,
                   options=dict(ftol=1e-12, maxiter=500))
    P3, P5 = res.x[:3], res.x[3:]
    P7 = P5 * np.array([1, -1, 1])                            # doi xung qua y=0
    P6 = P5 + P7 - P4                                         # hinh binh hanh cung
    return dict(P1=P1, P2=P2, P3=P3, P4=P4, P5=P5, P6=P6), res.x, res.fun


def full_structure(Q):
    """1/4 -> toan bo bang doi xung. Tra ve dict (u,v) -> toa do."""
    quarter = {(0, 1): Q["P1"], (0, 3): Q["P2"], (-1, 2): Q["P3"],
               (-1, 0): Q["P4"], (-2, 1): Q["P5"], (-3, 0): Q["P6"]}
    pts = {}
    for (u, v), p in quarter.items():
        for su in (1, -1):
            for sv in (1, -1):
                pts[(su * u, sv * v)] = p * np.array([su, sv, 1])
    return pts


# Cac canh cua crease pattern (Fig. 2a)
def pattern_edges():
    E = set()
    vals = [-3, -1, 1, 3]
    nodes = {((a + b) // 2, (a - b) // 2) for a in vals for b in vals}
    for a in vals:                                     # duong u+v=a, u-v=a
        for f in (lambda n: n[0] + n[1], lambda n: n[0] - n[1]):
            line = sorted([n for n in nodes if f(n) == a])
            E |= {(line[i], line[i + 1]) for i in range(len(line) - 1)}
    for cu, cv in [(-1, 1), (0, 2), (1, 1), (-1, -1), (0, -2), (1, -1)]:
        E.add(((cu, cv + 1), (cu, cv - 1)))           # duong thang dung
    E.add(((-1, 0), (1, 0)))                          # duong ngang qua O
    return list(E)


EDGES = pattern_edges()


def run(mode, th1_max=np.radians(60), steps=150, ratio=0.5):
    """theta2 = ratio * theta1 (bai bao khong cho lich trinh cu the -> tu chon)."""
    # Chon nhanh: z5 = (y3^2 + z3^2 - 2*l1*y3) / (2*z3)  -> ngon tay quay XUONG khi P3 di xuong
    # Tu the ban dau: ngon tay quay quanh truc P3P4 (truc y) mot goc PHI0
    #   Mode I: spacer ep ngon tay xuong;  Mode II: ngon tay lech len
    s = -1.0 if mode == 1 else 1.0
    P5 = P0["P4"] + np.array([-L2 * np.cos(PHI0), L1, s * L2 * np.sin(PHI0)])
    g = np.r_[P0["P3"], P5]
    hist, resid, ths = [], [], []
    for th1 in np.linspace(0, th1_max, steps + 1):
        Q, g, f = solve_step(th1, ratio * th1, g, mode)
        # Dung khi ngon tay da thang dung (dau ngon P6 nam ngay duoi P4) - tu the kep Fig. 2(b)
        if mode == 1 and Q["P6"][0] >= P0["P4"][0]:
            break
        hist.append(full_structure(Q)); resid.append(f); ths.append(th1)
    return hist, np.array(ths), np.array(resid)


def draw3d(ax, pts, color, title=""):
    ref = full_structure(P0)
    for a, b in EDGES:
        ax.plot(*zip(ref[a], ref[b]), color="0.65", ls="--", lw=0.8)
    for a, b in EDGES:
        ax.plot(*zip(pts[a], pts[b]), color=color, lw=2.5)
    ax.scatter(0, 0, 0, color="k", s=12)
    ax.set_title(title); ax.set_box_aspect((2, 1.2, 1.2)); ax.set_axis_off()
    ax.set_xlim(-3 * L2, 3 * L2); ax.set_ylim(-3.5 * L1, 3.5 * L1); ax.set_zlim(-2.5 * L2, 1.5 * L2)
    ax.view_init(elev=22, azim=-55)


def draw2d(ax, pts, i, j, names, title, xl, yl):
    for a, b in EDGES:
        ax.plot([pts[a][i], pts[b][i]], [pts[a][j], pts[b][j]], color="tab:orange", lw=2)
    lab = {"P1": (0, 1), "P2": (0, 3), "P3": (-1, 2), "P4": (-1, 0),
           "P5": (-2, 1), "P6": (-3, 0), "P7": (-2, -1)}
    for nm in names:
        p = pts[lab[nm]]
        ax.annotate(nm, (p[i], p[j]), xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="0.6", ls="--"); ax.set_aspect("equal"); ax.invert_xaxis()
    ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Mo phong gripper origami Kan 2019 (va bien the)")
    ap.add_argument("--L1", type=float, default=10.0, help="canh doc tam giac co so (mm)")
    ap.add_argument("--L2", type=float, default=20.0, help="canh ngang tam giac co so (mm)")
    ap.add_argument("--tag", default="", help="hau to ten file ket qua, vd _v6")
    args = ap.parse_args()
    set_geometry(args.L1, args.L2)
    T = args.tag
    print("Kich thuoc: l1 = %.3f, l2 = %.3f, l3 = %.3f mm" % (L1, L2, L3))
    H1, TH, r1 = run(mode=1)
    H2, _, r2 = run(mode=2, th1_max=TH[-1], steps=len(TH) - 1)
    print("Phan du F lon nhat (do gian canh): Mode I %.3g, Mode II %.3g" % (r1.max(), r2.max()))

    # Input = dich chuyen P2 vao trong theo y; Output = do co khe 2 dau ngon tay
    def io(H):
        y2 = np.array([h[(0, 3)][1] for h in H])
        gap = np.array([np.linalg.norm(h[(-3, 0)] - h[(3, 0)]) for h in H])
        return y2[0] - y2, gap[0] - gap
    xin, yout = io(H1)
    k, b = np.polyfit(xin, yout, 1)
    print("Mode I: he so khuech dai (fit tuyen tinh) = %.2f   [bai bao: 8.93 mo phong, 3.79 thuc nghiem]" % k)

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(2, 3, 1)
    ref = full_structure(P0)
    for a, b_ in EDGES:
        ax.plot(*zip(ref[a][:2], ref[b_][:2]), "k", lw=1.5)
    for nm, uvp in {"P1": (0, 1), "P2": (0, 3), "P3": (-1, 2), "P4": (-1, 0),
                    "P5": (-2, 1), "P6": (-3, 0), "P7": (-2, -1), "O": (0, 0)}.items():
        ax.annotate(nm, ref[uvp][:2] if uvp in ref else (0, 0), xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) Crease pattern")

    Xf = H1[-1]
    draw2d(fig.add_subplot(2, 3, 2), Xf, 0, 2, ["P1", "P2", "P3", "P4", "P5", "P6"],
           "(b) Mode I - mat xOz", "x (mm)", "z (mm)")
    draw2d(fig.add_subplot(2, 3, 3), Xf, 1, 2, ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
           "(c) Mode I - mat yOz", "y (mm)", "z (mm)")
    draw3d(fig.add_subplot(2, 3, 4, projection="3d"), H1[-1], "tab:orange", "(d) Mode I (co spacer, z5<=0)")
    draw3d(fig.add_subplot(2, 3, 5, projection="3d"), H2[-1], "tab:blue", "(e) Mode II (khong spacer)")

    ax = fig.add_subplot(2, 3, 6)
    ax.plot(xin, yout, "s-", ms=3, color="0.3", label="Mo phong Mode I")
    ax.plot(xin, k * xin + b, "r-", label=f"y = {k:.2f}x {b:+.2f}")
    ax.set_xlabel("Input displacement - P2 (mm)"); ax.set_ylabel("Output displacement - khe P6P6' (mm)")
    ax.grid(alpha=.3); ax.legend(); ax.set_title("Fig. 3(b)")
    fig.tight_layout(); fig.savefig(f"fig2_fig3_paper_method{T}.png", dpi=130)

    # Fig. 3(a): chong cac tu the
    fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(projection="3d")
    cmap = plt.get_cmap("viridis")
    for n in range(0, len(H1), max(1, len(H1) // 12)):
        for a, b_ in EDGES:
            if a[0] <= 0 and b_[0] <= 0:              # nua trai nhu Fig. 3(a)
                ax.plot(*zip(H1[n][a], H1[n][b_]), color=cmap(n / len(H1)), lw=1.3)
    ax.set_box_aspect((1.2, 1.2, 1.2)); ax.view_init(elev=15, azim=-70)
    ax.set_title("Fig. 3(a) - qua trinh chuyen tu the (nua trai)")
    fig.savefig(f"fig3a_pose_transition{T}.png", dpi=130)

    for H, c, fn, t in ((H1, "tab:orange", f"mode1_paper{T}.gif", "Mode I"),
                        (H2, "tab:blue", f"mode2_paper{T}.gif", "Mode II")):
        f = plt.figure(figsize=(6, 4.5)); a3 = f.add_subplot(projection="3d")
        def upd(n):
            a3.cla(); draw3d(a3, H[n], c, f"{t}   theta1 = {np.degrees(TH[n]):.0f} deg")
        animation.FuncAnimation(f, upd, frames=range(0, len(H), 2)).save(fn, writer="pillow", fps=12)
        plt.close(f)
    print(f"Da luu: fig2_fig3_paper_method{T}.png, fig3a_pose_transition{T}.png, mode1_paper{T}.gif, mode2_paper{T}.gif")
