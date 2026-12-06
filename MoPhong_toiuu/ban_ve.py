"""Ban ve kich thuoc gripper om vat: python ban_ve.py embrace_best_1.json om_2dot_kichthuoc.png"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MV = dict(CI="V", DG="M", CC="M", AC="M", AD="V", CD="M", DE="M", BC="M", AB="V", BX="M", BB="M")
COL = dict(M="#d7191c", V="#1f4fd8", B="#111111")
DIM = "#555555"

p = json.load(open(sys.argv[1], encoding="utf-8"))["p"]
gx, gy, a, b, lf, wt, H, gam, lx = (p[k] for k in ("gx", "gy", "a", "b", "lf", "wt", "H", "gam", "lx"))
cx = gx + a
f = dict(C=(-cx, gy), D=(-gx, gy + b), E=(-gx, gy + 3 * b), A=(-cx, gy + 2 * b), B=(-cx - a, gy + b))
f["X"] = (f["B"][0] - lx * np.cos(gam), f["B"][1] + lx * np.sin(gam))
f["L"] = (f["B"][0] - lf, wt)
f = {k: np.array(v) for k, v in f.items()}
ln = lambda u, v: np.linalg.norm(f[u] - f[v])

fig = plt.figure(figsize=(17, 11.5))
ax = fig.add_axes([0.01, 0.27, 0.66, 0.69])
for sx in (1, -1):
    for sy in (1, -1):
        m = np.array([sx, sy])
        for u, v, k in (("A", "E", "B"), ("A", "X", "B"), ("X", "L", "B"), ("A", "C", MV["AC"]), ("A", "D", MV["AD"]), ("C", "D", MV["CD"]),
                        ("D", "E", MV["DE"]), ("B", "C", MV["BC"]), ("A", "B", MV["AB"]), ("B", "X", MV["BX"])):
            q, r = f[u] * m, f[v] * m
            ax.plot([q[0], r[0]], [q[1], r[1]], color=COL[k], lw=1.5, solid_capstyle="round")
for sy in (1, -1):
    for n, k in (("C", MV["CI"]), ("D", MV["DG"]), ("E", "B")):
        ax.plot([f[n][0], -f[n][0]], [f[n][1] * sy] * 2, color=COL[k], lw=1.5)
for sx in (1, -1):
    for n, k in (("C", MV["CC"]), ("B", MV["BB"]), ("L", "B")):
        ax.plot([f[n][0] * sx] * 2, [f[n][1], -f[n][1]], color=COL[k], lw=1.5)

off = dict(A=(0, 6), B=(-3, -13), C=(-9, -12), D=(6, -11), E=(-3, 6), X=(-3, 6), L=(-12, 3))
for n, q in f.items():
    ax.plot(*q, "o", color="k", ms=3.5)
    ax.annotate(n, q, xytext=off[n], textcoords="offset points", fontsize=12, weight="bold")
ax.plot(0, 0, "+", color="k", ms=12); ax.annotate("O (0,0)", (0, 0), xytext=(6, 4), textcoords="offset points", fontsize=10)
ax.plot([-90, 104], [0, 0], color="0.7", lw=.7, ls="-."); ax.plot([0, 0], [-44, 82], color="0.7", lw=.7, ls="-.")


def hdim(x, y0, row, txt):
    """Kich thuoc ngang tu O toi x, duong kich thuoc o cao do row."""
    ax.plot([x, x], [y0 + 1, row + 1], color=DIM, lw=.5); ax.plot([0, 0], [row - 1, row + 1], color=DIM, lw=.5)
    ax.annotate("", (x, row), (0, row), arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=.7, shrinkA=0, shrinkB=0))
    if abs(x) < 10:                                       # khoang ngan: ghi so ben ngoai mui ten
        ax.text(x - 1.5, row, txt, ha="right", va="center", fontsize=10, color="#222222")
    else:
        ax.text(x / 2, row + .5, txt, ha="center", va="bottom", fontsize=10, color="#222222", backgroundcolor="white")


def vdim(y, x0, col, txt):
    """Kich thuoc dung tu truc x toi y, duong kich thuoc o hoanh do col."""
    ax.plot([x0 + 1, col + 1], [y, y], color=DIM, lw=.5); ax.plot([col - 1, col + 1], [0, 0], color=DIM, lw=.5)
    ax.annotate("", (col, y), (col, 0), arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=.7, shrinkA=0, shrinkB=0))
    ax.text(col - .4, y / 2, txt, ha="right", va="center", rotation=90, fontsize=10, color="#222222")


for k, n in enumerate("DCBXL"):
    y0 = dict(D=f["E"][1], C=f["A"][1]).get(n, f[n][1])   # duong gióng khong de len nep
    hdim(f[n][0], y0, 44 + 7 * k, f"{-f[n][0]:.2f}")
for k, (n, cl) in enumerate((("C", 0), ("L", 0), ("B", 0), ("A", 0), ("X", 0), ("E", 0))):
    vdim(f[n][1], -f[n][0], 83 + 4 * k, f"{f[n][1]:.2f}")
# kich thuoc tong
ax.annotate("", (f["L"][0], -47), (-f["L"][0], -47), arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=.7, shrinkA=0, shrinkB=0))
ax.plot([f["L"][0]] * 2, [-f["L"][1] - 1, -48], color=DIM, lw=.5); ax.plot([-f["L"][0]] * 2, [-f["L"][1] - 1, -48], color=DIM, lw=.5)
ax.text(0, -46.5, f"Tổng dài {-2 * f['L'][0]:.2f}  |  Tổng rộng {2 * f['E'][1]:.2f}", ha="center", va="bottom", fontsize=11, weight="bold", backgroundcolor="white")
ax.set_aspect("equal"); ax.set_xlim(-92, 106); ax.set_ylim(-52, 82); ax.axis("off")
ax.set_title("Mẫu gấp phẳng, đơn vị mm, nhìn từ phía cáp (+z). Bốn góc phần tư đối xứng qua trục x và y", fontsize=13, loc="left")
for i, (k, t) in enumerate((("M", "Mountain"), ("V", "Valley"), ("B", "Đường cắt (biên tấm)"))):
    ax.plot([], [], color=COL[k], lw=2, label=t)
ax.legend(loc="upper right", frameon=False, fontsize=10)


def table(rect, title, rows, cols, widths):
    t = fig.add_axes(rect); t.axis("off"); t.set_title(title, fontsize=12, loc="left", weight="bold")
    tb = t.table(cellText=rows, colLabels=cols, colWidths=widths, loc="upper left", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.32)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#bbbbbb"); cell.set_linewidth(.5)
        if r == 0:
            cell.set_facecolor("#eeeeee")


table([.69, .70, .29, .26], "Tọa độ đỉnh (góc phần tư x<0, y>0)", [[n, f"{f[n][0]:.2f}", f"{f[n][1]:.2f}"] for n in "CDEABXL"],
      ["Đỉnh", "x (mm)", "y (mm)"], [.25, .37, .37])
rows = [[f"{u}–{v}", f"{ln(u, v):.2f}", {"M": "Mountain", "V": "Valley"}[MV[u + v]]] for u, v in
        ("AC", "AD", "CD", "DE", "BC", "AB", "BX")]
rows += [["C–C' (qua trục x)", f"{2 * gy:.2f}", "Mountain"], ["B–B' (qua trục x)", f"{2 * f['B'][1]:.2f}", "Mountain"],
         ["C–C đối (qua trục y)", f"{2 * cx:.2f}", "Valley"], ["D–D đối (qua trục y)", f"{2 * gx:.2f}", "Mountain"]]
table([.69, .335, .29, .34], "Nếp gấp", rows, ["Nếp", "Dài (mm)", "Loại"], [.46, .25, .28])
rows = [["A–E", f"{ln('A', 'E'):.2f}"], ["A–X", f"{ln('A', 'X'):.2f}"], ["X–L", f"{ln('X', 'L'):.2f}"],
        ["L–L' (đầu ngón)", f"{2 * wt:.2f}"], ["E–E đối (đầu dải)", f"{2 * gx:.2f}"]]
table([.69, .07, .29, .24], "Đường cắt", rows, ["Cạnh", "Dài (mm)"], [.6, .39])

al = np.degrees(np.arctan2(b, a))
rows = [["C–D, B–C, A–B, A–D so với trục x", f"±{al:.2f}°"], ["∠CAD = ∠CAB = ∠ACD = ∠ACB", f"{90 - al:.2f}°"],
        ["∠ADC = ∠ABC", f"{2 * al:.2f}°"],
        ["γ: B–X so với trục −x", f"{np.degrees(gam):.2f}°"], ["∠ABX", f"{180 - np.degrees(gam) - al:.2f}°"]]
table([.02, .05, .27, .18], "Góc kiểm tra", rows, ["Góc", "Giá trị"], [.76, .23])

# mat ben: cap
s = fig.add_axes([.31, .03, .35, .22])
yE = f["E"][1]
s.plot([-yE, yE], [0, 0], color="k", lw=2.5)
yg = p.get("yg", 0.0)
for sg in (1, -1):
    s.plot([sg * yE, sg * yg], [0, H], color="#2a9d8f", lw=1.4)
    s.plot(sg * yg, H, "o", mfc="w", color="k", ms=8)
s.annotate("", (58, H), (58, 0), arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=.7))
s.plot([yg, 60], [H, H], color=DIM, lw=.5); s.plot([yE, 60], [0, 0], color=DIM, lw=.5)
s.text(60, H / 2, f"H = {H:.2f}", va="center", fontsize=10.5)
s.text(-yE - 4, H * .45, f"cáp mỗi nhánh {np.hypot(yE - yg, H):.2f}", ha="right", fontsize=10.5, color="#1b7f73")
s.text(-yg - 6, H, f"điểm dẫn cáp, y = ±{yg:.0f}" if yg else "điểm dẫn cáp, trên tâm O", ha="right", va="center", fontsize=10.5)
s.text(0, -7, f"Tấm phẳng nhìn dọc trục x. Cáp buộc tại giữa cạnh E–E, y = ±{yE:.2f}", ha="center", va="top", fontsize=10.5)
s.set_aspect("equal"); s.set_xlim(-150, 130); s.set_ylim(-26, H + 10); s.axis("off")
fig.savefig(sys.argv[2], dpi=140, facecolor="white")
print("Da luu", sys.argv[2])
