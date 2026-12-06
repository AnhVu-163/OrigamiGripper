"""Ve 2 hinh: gap_dung_huong.png, dau_silicone.png. python ve_sua_loi.py"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import core, embrace as em
import chan_mot_chieu as cm
import dau_silicone as ds
p, T, st, d = cm.p, cm.T, cm.st, np.degrees
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUT, GRID = "#2b2b28", "#6f6e68", "#e4e3de"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)


S = np.arange(3, 50.5, 1.0)
rows = []
for sv in S:
    A = cm.scan(sv, step=.1)
    m1 = (A[:, 1] < 0) & (A[:, 3] > 0); m2 = A[:, 3] < 0
    rows.append((A[m1][np.argmin(A[m1, 0])] if m1.any() else [np.nan] * 7, A[m2][np.argmin(A[m2, 0])] if m2.any() else [np.nan] * 7, A[np.argmin(A[:, 0])]))
W1, W2, G = (np.array([r[i] for r in rows]) for i in range(3))
Ed = np.interp(S, T[:, 0], T[:, 5]); Pd = np.interp(S, T[:, 0], d(T[:, 3]))
W1[W1[:, 0] > 2 * Ed] = np.nan; W2[W2[:, 0] > 2 * Ed] = np.nan
print("nhanh sai het o s:", S[np.isfinite(W1[:, 0])].max(), "toan cuc ve dung tu s:", S[np.abs(d(G[:, 3]) - Pd) < 1.5].min())
print("E dung/sai1/sai2 tai s=3,10,20,30:", [(round(float(Ed[i]), 3), round(float(W1[i, 0]), 3), round(float(W2[i, 0]), 3)) for i in (0, 7, 17, 27)])

fig = plt.figure(figsize=(15, 10), facecolor="white")
fig.text(.02, .965, "Ngón gập sai hướng: nguyên nhân và cách chặn", fontsize=17, weight="bold")
fig.text(.02, .935, "Ba cách gập cùng xuất phát từ tấm phẳng, tại cùng độ rút cáp s = 20 mm. Nếp đồng đều, không có chặn.", fontsize=12, color=MUT)
i20 = list(S).index(20.0)


def pose3(ax, r, ttl, sub):
    t1, ps = np.array([r[1]]), np.array([r[2]])
    P, phi, _ = core.pose(p, t1, ps, branch=int(r[5]))
    th = np.array([r[3] + r[4]])
    V, Tr, lab = em.mesh(p, P, th, 0)
    cmap = dict(c="#90a4ae", t="#b7d3f6", s="#deebfb", A="#c9c6e8", K="#bfe6d3", p="#ffcc9e", d="#eb6834")
    ax.add_collection3d(Poly3DCollection(V[Tr], facecolors=[cmap.get(l[0], "#c9c6e8") for l in lab], edgecolors="#55554f", linewidths=.25))
    ax.set_xlim(-65, 65); ax.set_ylim(-45, 45); ax.set_zlim(-48, 42); ax.set_box_aspect((130, 90, 90), zoom=1.22)
    ax.view_init(10, -62); ax.set_axis_off()
    ax.text2D(.5, 1.0, ttl, transform=ax.transAxes, ha="center", fontsize=13, weight="bold")
    ax.text2D(.5, .94, sub, transform=ax.transAxes, ha="center", fontsize=11, color=MUT)


i = int(np.argmin(abs(T[:, 0] - 20)))
rd = [T[i, 5], T[i, 1], T[i, 2], T[i, 3], st["th"][i] - st["phi"][i], -1, 1]
for k, (r, a, b) in enumerate(((rd, "Đúng: đường thiết kế", f"E = {Ed[i20]:.2f} k, đốt gốc φ = {d(rd[3]):.0f}°"),
                               (W1[i20], "Sai 1: hình thang gập xuống", f"E = {W1[i20,0]:.2f} k, φ = {d(W1[i20,3]):.0f}°, năng lượng thấp nhất"),
                               (W2[i20], "Sai 2: ngón gập lên phía vỏ", f"E = {W2[i20,0]:.2f} k, φ = {d(W2[i20,3]):.0f}°"))):
    pose3(fig.add_axes([.01 + k * .33, .47, .32, .43], projection="3d"), r, a, b)

ax = fig.add_axes([.06, .08, .26, .36]); clean(ax)
ms = S <= 34
ax.axhline(1, color=C1, lw=2, label="Đúng")
ax.plot(S[ms], (W1[:, 0] / Ed)[ms], color=C2, lw=2, label="Sai 1")
ax.plot(S[ms], (W2[:, 0] / Ed)[ms], color=C3, lw=2, label="Sai 2")
ax.set_xlim(0, 36); ax.set_ylim(.55, 1.3)
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=11)
ax.set_xlabel("Độ rút cáp s (mm)"); ax.set_ylabel("Năng lượng so với đường đúng")
ax.set_title("Nằm dưới đường đúng là được ưu tiên", loc="left", fontsize=12.5)
ax = fig.add_axes([.39, .08, .26, .36]); clean(ax)
ax.plot(S, Pd, color=C1, lw=2, label="Có chặn")
ax.plot(S, d(G[:, 3]), color=C2, lw=2, label="Không chặn")
ax.legend(frameon=False, loc="upper left", fontsize=11)
ax.set_xlabel("Độ rút cáp s (mm)"); ax.set_ylabel("Góc đốt gốc φ (°)"); ax.set_xlim(0, 50); ax.set_ylim(0, 115)
ax.set_title("Góc gốc của trạng thái năng lượng thấp nhất", loc="left", fontsize=12.5)

# chi tiet nep mot chieu (so do, khong theo ti le)
ax = fig.add_axes([.68, .05, .31, .41]); ax.set_aspect("equal"); ax.axis("off")
a = np.radians(14)
R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
h = 1.6
ax.add_patch(Polygon([(-16, -h), (-.15, -h), (-.15, -.1), (-1.3, h), (-16, h)], fc="#cfd8dc", ec=INK))
ax.add_patch(Polygon((R @ np.array([(16, -h), (.15, -h), (.15, -.1), (1.3, h), (16, h)]).T).T, fc="#b7d3f6", ec=INK))
ax.plot([-16, 0], [0, 0], color=C2, lw=2.4); q = R @ np.array([[0, 16], [0, 0]]); ax.plot(q[0], q[1], color=C2, lw=2.4)
b0 = R @ np.array([9, -h]); b1 = R @ np.array([.5, -h])
ax.add_patch(Polygon([(-8, -h), (-8, -h - 1.3), tuple(b0 + (0, -1.3)), tuple(b0), tuple(b1), (-.4, -h)], fc=C1, ec=INK))
L = dict(arrowstyle="-", color=MUT, lw=.8)
ax.annotate("rãnh vát phía lõm\ncho nếp gập tới góc lớn nhất", (0, 1.6), xytext=(-16, 8.5), fontsize=11, arrowprops=L)
ax.annotate("màng TPU giữa bề dày\ngiữ đúng trục nếp", (-9, 0), xytext=(-21, -11), fontsize=11, arrowprops=L)
ax.annotate("lưỡi chặn phía lồi: tựa vào\ntấm kia tại góc chờ", (5, -2.4), xytext=(1, -11), fontsize=11, arrowprops=L)
ax.set_xlim(-22, 25); ax.set_ylim(-14, 13)
ax.set_title("Bản lề một chiều, sơ đồ không theo tỉ lệ", loc="left", fontsize=12.5)
fig.savefig("gap_dung_huong.png", dpi=125, facecolor="white"); plt.close(fig)

# ------------ dau silicone
R_ = json.load(open("dau_silicone.json"))
NEM = [4.0, 9.0]
pick = lambda n, E, t=NEM: next(x for x in R_ if x["name"] == n and x["E"] == E and x["t"] == t)
t0, t1_ = NEM
lf, xe, RND = p["lf"], p["lf"] + ds.LO, ds.RND
xs = np.linspace(ds.XI0, xe, 90)
ths = (t0 + (t1_ - t0) * xs / lf) * np.where(xs > xe - RND, np.sqrt(np.maximum(1 - ((xs - xe + RND) / RND) ** 2, 0)), 1)
fig = plt.figure(figsize=(15, 10), facecolor="white")
fig.text(.02, .965, "Đầu ngón silicone: đệm hình nêm đúc trên đốt ngoài", fontsize=17, weight="bold")
fig.text(.02, .935, "Đơn vị mm. Đệm chỉ nằm trên đốt ngoài, không phủ qua nếp, nên không cản gập.", fontsize=12, color=MUT)
ax = fig.add_axes([.04, .50, .46, .40]); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Polygon(np.r_[np.c_[xs, -ths], [[xs[-1], 2.6], [lf + 1.2, 2.6], [lf + 1.2, 0], [xs[0], 0]]], fc="#ffcfa8", ec=C2, lw=1.4))
ax.add_patch(Rectangle((0, 0), lf, 2, fc="#cfd8dc", ec=INK))
for c in (7, 13, 18):
    ax.add_patch(Rectangle((c - 1.5, -.5), 3, 3, fc="#ffcfa8", ec=C2)); ax.add_patch(Rectangle((c - 3, 2), 6, 1, fc="#ffcfa8", ec=C2))


def dimh(a, b, y, t):
    ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="<|-|>", color=MUT, lw=.8, shrinkA=0, shrinkB=0)); ax.text((a + b) / 2, y + .45, t, ha="center", fontsize=11)


dimh(0, lf, 5, "đốt ngoài 21,3"); dimh(lf, xe, 5, "nhô 3"); dimh(0, 2, -6.4, "2")
ax.plot([0, 0], [2, 5.5], color=MUT, lw=.5); ax.plot([lf, lf], [2, 5.5], color=MUT, lw=.5); ax.plot([xe, xe], [0, 5.5], color=MUT, lw=.5)
ax.plot([0, 0], [0, -6.8], color=MUT, lw=.5); ax.plot([2, 2], [-4.6, -6.8], color=MUT, lw=.5)
LL = dict(arrowstyle="-", color=MUT, lw=.8)
ax.annotate("dày 4,5 ở gốc", (2.2, -4.2), xytext=(4, -9.5), fontsize=11, arrowprops=LL)
ax.annotate("dày nhất 8,3 cách nếp 18, bo tròn 6 mm cuối", (18.3, -8.3), xytext=(12, -11.5), fontsize=11, arrowprops=LL)
ax.annotate("nấm khóa Ø3, mũ Ø6\nđúc xuyên qua tấm", (21, 2.6), xytext=(26, 1.2), fontsize=11, arrowprops=LL)
ax.annotate("nếp B-B'", (0, 1), xytext=(-8, 1), fontsize=11, va="center", arrowprops=LL)
ax.text(3, .9, "tấm 2", ha="center", va="center", fontsize=10.5)
ax.text(10, -2.6, "silicone", ha="center", va="center", fontsize=11)
ax.set_xlim(-9, 42); ax.set_ylim(-13, 9)
ax.set_title("Mặt cắt dọc giữa ngón, mặt dưới hướng vào vật", loc="left", fontsize=12.5)

ax = fig.add_axes([.53, .50, .22, .40]); ax.set_aspect("equal"); ax.axis("off")
xiX, yX, yB, wt = ds.xiX, ds.yX, ds.yB, ds.wt
out = [(0, yB), (xiX, yX), (lf, wt), (lf, -wt), (xiX, -yX), (0, -yB)]
ax.add_patch(Polygon([(y, -x) for x, y in out], fc="#cfd8dc", ec=INK))
xa = np.linspace(2, xe, 40); w = np.where(xa < lf, yX + (wt - yX) * (xa - xiX) / (lf - xiX), wt) - 1
ax.add_patch(Polygon(np.r_[np.c_[w, -xa], np.c_[-w[::-1], -xa[::-1]]], fc="#ffcfa8", ec=C2, alpha=.85))
for x, y in ((7, 0), (7, 15), (7, -15), (13, 0), (13, 11), (13, -11), (18, 0)):
    ax.add_patch(Circle((y, -x), 1.5, fc="white", ec=C2))
ax.text(0, -30, f"rộng {2*(yX-1):.0f} ở gốc, {2*(wt-1):.0f} ở đầu", ha="center", fontsize=11)
ax.set_xlim(-42, 42); ax.set_ylim(-34, 4); ax.set_title("Nhìn từ phía vật", loc="left", fontsize=12.5)

ax = fig.add_axes([.76, .50, .23, .40]); ax.set_aspect("equal"); ax.axis("off")
r = pick("tru D60", .3)
s1 = em.state(p, np.array([r["t1"]]), np.array([r["psi"]]))
Hh, Bp, Tp = em.chain(p, s1["phi"], s1["th"]); the = s1["th"][0]
ax.add_patch(Circle((0, -31), 30, fc="#e7e6e1", ec=MUT))
ax.text(0, -31, "D = 60", ha="center", fontsize=11)
u = np.array([np.cos(the), -np.sin(the)]); n = np.array([-np.sin(the), -np.cos(the)])
for sx in (1, -1):
    pts = Bp[0] + xs[:, None] * u + ths[:, None] * n
    ax.add_patch(Polygon(np.r_[[Bp[0] + xs[0] * u], pts, [Bp[0] + xe * u]] * [sx, 1], fc="#ffcfa8", ec=C2, zorder=4))
    c = np.array([[Hh[0, 0], 0], Bp[0], Tp[0]]) * [sx, 1]
    ax.plot(c[:, 0], c[:, 1], color=INK, lw=3, zorder=5, solid_capstyle="round")
ax.plot([-30, 30], [0, 0], color=MUT, lw=3)
ax.set_xlim(-58, 58); ax.set_ylim(-70, 8); ax.set_title("Tư thế ôm D = 60, cáp 10 N", loc="left", fontsize=12.5)

ax = fig.add_axes([.06, .08, .55, .34]); clean(ax)
names = [("tru D40", "Trụ D40"), ("tru D60", "Trụ D60"), ("tru D80", "Trụ D80"), ("cau D50", "Cầu D50"), ("hop 30", "Hộp 30")]
ser = [(50., "Đệm cứng", C1), (.3, "Silicone E 0,3 MPa", C2), (.1, "Silicone E 0,1 MPa", C3)]
for j, (nm, lb) in enumerate(names):
    for k, (E, l, c) in enumerate(ser):
        v = pick(nm, E)["A"]
        ax.bar(j + (k - 1) * .27, v, .25, color=c, label=l if j == 0 else None)
        if k:
            ax.text(j + (k - 1) * .27, v + 4, f"{v:.0f}", ha="center", fontsize=10.5)
ax.set_xticks(range(5)); ax.set_xticklabels([b for _, b in names]); ax.tick_params(axis="x", length=0); ax.set_ylabel("Diện tích tiếp xúc mỗi ngón (mm²)")
ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=11)
ax = fig.add_axes([.68, .08, .29, .34]); clean(ax)
lab = ("tru D40", "tru D60", "tru D80")
for k, (l, t) in enumerate((("Phẳng 8", 8.0), ("Nêm 4–9", NEM))):
    v = [ds.hold(pick(n, .3, t), .3) for n in lab]
    xp = np.arange(3) + (k - .5) * .34
    ax.bar(xp, v, .32, color=(C1, C2)[k], label=l)
    for a_, b_ in zip(xp, v):
        ax.text(a_, b_ + .08, f"{b_:.1f}".replace(".", ","), ha="center", fontsize=10.5)
ax.set_xticks(range(3)); ax.set_xticklabels(["Trụ D40", "Trụ D60", "Trụ D80"]); ax.tick_params(axis="x", length=0)
ax.set_ylabel("Ước lực giữ khi vật trơn, μ = 0,3 (N)")
ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=11)
fig.text(.06, .015, "Đệm cứng gần như tiếp xúc theo đường, trị số của nó bị giới hạn bởi lưới tính. Lực cáp 10 N, k = 5 N·mm/rad, đệm nêm trừ khi ghi khác.", fontsize=11, color=MUT)
fig.savefig("dau_silicone.png", dpi=125, facecolor="white")
