"""
Mo phong gap cung (rigid folding) gripper origami cua
Yan, Xu, Chuang - "A Dual-Morphing Pneumatic Origami Gripper", Actuators 2025, 14, 166.
(Chi xet giai doan gap cung - muc 2.2.1; bo qua phan khi nen.)
Giao dien ket qua theo cung bo cuc voi MoPhong_kan2019/kan2019_paper_method.py.

Y tuong:
  1. Chi xet 1/4 mo hinh (doi xung qua truc x va truc y), diem a..f theo Bang 1.
  2. Dau vao: goc nghieng beta cua canh hinh thang (con truot keo 2 tab lai gan nhau).
  3. Mode I  (nhanh kep): ngon tay quay xuong goc eta = 2*atan(1/sin(beta))
       (quan he nay giu dung chieu dai moi canh - xem check_rigid();
        cong thuc (1)-(3) trong bai tuong duong voi beta_bai = 2*beta).
     Mode II (nhanh thu 2 tu trang thai phang): ca dai y > h1 lat quanh duong y = h1,
       ngon tay giu phang -> khong kep. Nhanh nay bi chan neu gan dung mountain/valley
       (doan c-g la valley, doan c-d la mountain).
  4. Lay doi xung -> toan bo cau truc; dau ra = do co khe giua hai dau ngon tay.

Chay: python yan2025_sim.py                         (mau goc Yan 2025)
      python yan2025_sim.py --cut --tag _batgiac    (mau bat giac: cat 4 goc theo duong d-e)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

# ------------------------------------------------------------- tham so (mm)
# Kich thuoc do tu Fig. 1(d)/Fig. 3; tam trai phang 180 x 60 mm (+ 2 tab = 80 mm)
L1, L2 = 35.0, 55.0          # nua tam giua / chieu dai ngon tay
H1, H2 = 10.0, 20.0          # nua dai giua / be rong canh hinh thang
L3 = L1 - H2                 # nep cheo 45 do: c -> e
BETA_END = np.radians(90)    # gap den khi ngon tay thang dung
CUT = False                  # True: cat 4 goc theo duong d-e -> vien bat giac


def eta_of_beta(beta):
    """Goc canh ngon tay (eta = pi: phang, eta = pi/2: thang dung)."""
    return 2 * np.arctan2(1.0, np.sin(beta))


def quadrant(beta, mode=1):
    """Diem dac trung 1/4 tren-phai (Bang 1) + g, h tren truc y."""
    cb, sb = np.cos(beta), np.sin(beta)
    if mode == 1:
        eta = eta_of_beta(beta)
        ce, se = np.cos(eta), np.sin(eta)
        P = dict(O=[0, 0, 0], a=[L1, 0, 0], g=[0, H1, 0], c=[L1, H1, 0],
                 b=[L1 - L2 * ce, 0, -L2 * se],
                 d=[L1 - L2 * ce, H1, -L2 * se],
                 e=[L3, H1 + H2 * cb, H2 * sb],
                 f=[L3 - (L1 + L2 - L3) * ce, H1 + H2 * cb, H2 * sb - (L1 + L2 - L3) * se],
                 h=[0, H1 + H2 * cb, H2 * sb])
    else:   # Mode II: ca dai y > h1 quay cung quanh duong y = h1
        P = dict(O=[0, 0, 0], a=[L1, 0, 0], g=[0, H1, 0], c=[L1, H1, 0],
                 b=[L1 + L2, 0, 0], d=[L1 + L2, H1, 0],
                 e=[L3, H1 + H2 * cb, H2 * sb],
                 f=[L1 + L2, H1 + H2 * cb, H2 * sb],
                 h=[0, H1 + H2 * cb, H2 * sb])
    return {k: np.array(v, float) for k, v in P.items()}


def panels():
    """Cac tam cung trong 1/4 mo hinh."""
    side = "cde" if CUT else "cdfe"
    return ["Oacg", "gceh", "abdc", side]


def edges():
    """Cac duong ve trong 1/4 mo hinh: nep gap + bien."""
    E = [("g", "c"), ("c", "d"), ("a", "c"), ("c", "e"),     # nep
         ("e", "h"), ("b", "d")]                              # bien
    E += [("e", "d")] if CUT else [("e", "f"), ("f", "d")]
    return E


def full(P):
    """1/4 -> toan bo bang doi xung. Tra ve list cac doan thang 3D."""
    segs = []
    for sx in (1, -1):
        for sy in (1, -1):
            m = np.array([sx, sy, 1.0])
            segs += [(P[p] * m, P[q] * m) for p, q in edges()]
    return segs


def check_rigid(mode):
    """Kiem chung gap cung: moi canh cua cac tam giu nguyen chieu dai."""
    P0 = quadrant(0.0, mode)
    err = 0
    for beta in np.linspace(0, BETA_END, 50):
        P = quadrant(beta, mode)
        for names in panels():
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    p, q = names[i], names[j]
                    err = max(err, abs(np.linalg.norm(P[p] - P[q]) - np.linalg.norm(P0[p] - P0[q])))
    return err


def run(mode, steps=60):
    B = np.linspace(0, BETA_END, steps + 1)
    return [quadrant(b, mode) for b in B], B


# ------------------------------------------------------------- ve
def draw3d(ax, P, color, title=""):
    for p, q in full(quadrant(0.0)):
        ax.plot(*zip(p, q), color="0.65", ls="--", lw=0.8)
    for p, q in full(P):
        ax.plot(*zip(p, q), color=color, lw=2.5)
    ax.scatter(0, 0, 0, color="k", s=12)
    W = L1 + L2
    ax.set_title(title); ax.set_box_aspect((2, 1.2, 1.2)); ax.set_axis_off()
    ax.set_xlim(-W, W); ax.set_ylim(-0.6 * W, 0.6 * W); ax.set_zlim(-0.8 * W, 0.4 * W)
    ax.view_init(elev=22, azim=-55)


def draw2d(ax, P, i, j, names, title, xl, yl):
    for p, q in full(P):
        ax.plot([p[i], q[i]], [p[j], q[j]], color="tab:orange", lw=2)
    for nm in names:
        p = P[nm]
        ax.annotate(nm, (p[i], p[j]), xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="0.6", ls="--"); ax.set_aspect("equal")
    ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)


def draw_pattern(ax):
    P = quadrant(0.0)
    for p, q in full(P):
        ax.plot([p[0], q[0]], [p[1], q[1]], "k", lw=1.5)
    for nm in ("abcdef" if not CUT else "abcde") + "O":
        ax.annotate(nm, P[nm][:2], xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) Crease pattern")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Mo phong gap cung gripper origami ho Yan 2025")
    ap.add_argument("--L1", type=float, default=L1, help="nua chieu dai tam giua (mm)")
    ap.add_argument("--L2", type=float, default=L2, help="chieu dai ngon tay (mm)")
    ap.add_argument("--H1", type=float, default=H1, help="nua be rong dai giua (mm)")
    ap.add_argument("--H2", type=float, default=H2, help="be rong canh hinh thang (mm)")
    ap.add_argument("--cut", action="store_true", help="cat 4 goc -> vien bat giac")
    ap.add_argument("--tag", default="", help="hau to ten file ket qua")
    args = ap.parse_args()
    L1, L2, H1, H2, CUT = args.L1, args.L2, args.H1, args.H2, args.cut
    L3 = L1 - H2
    assert L3 > 0, "can L1 > H2 de nep cheo 45 do nam trong tam"
    T = args.tag
    print("Kich thuoc: L1=%g L2=%g H1=%g H2=%g, cat goc=%s" % (L1, L2, H1, H2, CUT))
    print("Kiem tra gap cung: sai so chieu dai canh lon nhat = %.1e (Mode I), %.1e (Mode II) mm"
          % (check_rigid(1), check_rigid(2)))

    H1s, B = run(mode=1)
    H2s, _ = run(mode=2)

    # Input = hanh trinh con truot (do co khoang cach 2 tab); Output = do co khe 2 dau ngon tay
    def io(H):
        stroke = np.array([2 * (H[0]["e"][1] - P["e"][1]) for P in H])
        gap = np.array([2 * P["b"][0] for P in H])
        return stroke, gap[0] - gap
    xin, yout = io(H1s)
    k, b = np.polyfit(xin, yout, 1)
    r2 = 1 - np.sum((yout - (k * xin + b)) ** 2) / np.sum((yout - yout.mean()) ** 2)
    print("Mode I: khe dau ngon %.1f -> %.1f mm khi con truot di %.1f mm"
          % (2 * H1s[0]["b"][0], 2 * H1s[-1]["b"][0], xin[-1]))
    print("Mode I: he so khuech dai (fit tuyen tinh) = %.2f, R^2 = %.3f" % (k, r2))

    fig = plt.figure(figsize=(16, 9))
    draw_pattern(fig.add_subplot(2, 3, 1))
    Xf = H1s[-1]
    draw2d(fig.add_subplot(2, 3, 2), Xf, 0, 2, ["c", "b", "e", "h"] + ([] if CUT else ["f"]),
           "(b) Mode I - mat xOz", "x (mm)", "z (mm)")
    draw2d(fig.add_subplot(2, 3, 3), Xf, 1, 2, ["b", "c", "d", "e"],
           "(c) Mode I - mat yOz", "y (mm)", "z (mm)")
    draw3d(fig.add_subplot(2, 3, 4, projection="3d"), H1s[-1], "tab:orange", "(d) Mode I (nhanh kep)")
    draw3d(fig.add_subplot(2, 3, 5, projection="3d"), H2s[-1], "tab:blue", "(e) Mode II (lat dai canh)")

    ax = fig.add_subplot(2, 3, 6)
    ax.plot(xin, yout, "s-", ms=3, color="0.3", label="Mo phong Mode I")
    ax.plot(xin, k * xin + b, "r-", label=f"y = {k:.2f}x {b:+.2f}  (R2 = {r2:.3f})")
    ax.plot(*io(H2s), "--", color="tab:blue", label="Mode II")
    ax.set_xlabel("Input displacement - con truot (mm)")
    ax.set_ylabel("Output displacement - khe dau ngon (mm)")
    ax.grid(alpha=.3); ax.legend(); ax.set_title("Quan he vao/ra")
    fig.tight_layout(); fig.savefig(f"yan2025_overview{T}.png", dpi=130)

    # Chong cac tu the (nua trai) nhu Fig. 3(a) cua Kan 2019
    fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(projection="3d")
    cmap = plt.get_cmap("viridis")
    for n in range(0, len(H1s), max(1, len(H1s) // 12)):
        for p, q in full(H1s[n]):
            if p[0] <= 0 and q[0] <= 0:
                ax.plot(*zip(p, q), color=cmap(n / len(H1s)), lw=1.3)
    ax.set_box_aspect((1.2, 1.2, 1.2)); ax.view_init(elev=15, azim=-70)
    ax.set_title("Qua trinh chuyen tu the (nua trai)")
    fig.savefig(f"yan2025_pose_transition{T}.png", dpi=130)

    for H, c, fn, t in ((H1s, "tab:orange", f"yan2025_mode1{T}.gif", "Mode I"),
                        (H2s, "tab:blue", f"yan2025_mode2{T}.gif", "Mode II")):
        f = plt.figure(figsize=(6, 4.5)); a3 = f.add_subplot(projection="3d")
        def upd(n):
            a3.cla(); draw3d(a3, H[n], c, f"{t}   beta = {np.degrees(B[n]):.0f} deg")
        animation.FuncAnimation(f, upd, frames=range(0, len(H), 2)).save(fn, writer="pillow", fps=12)
        plt.close(f)
    print(f"Da luu: yan2025_overview{T}.png, yan2025_pose_transition{T}.png, "
          f"yan2025_mode1{T}.gif, yan2025_mode2{T}.gif")
