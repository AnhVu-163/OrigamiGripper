"""Gripper gon: kiem tra vi tri dan cap (H=30, yg=24), ve so do va GIF: python gripper_gon.py"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import core, embrace as em, evalgrip
import finalize_embrace as fe

H, YG, R, HOME = 30.0, 24.0, 10.0, 3.0
RY, RZ, RR = 20.0, 30.0, 4.5                   # con lan O9
ZD = RZ + RR + R                               # tam tang
FL0, FL1, TOP0, TOP1 = 27.0, 29.0, 58.0, 61.0  # day vo, nap
HX0, HX1, HY = -24.0, 44.0, 36.0               # vo
SY0, SY1, SZ = -12.0, 33.0, 24.7               # than servo
SX0, SX1 = 6.0, 41.0
RIBX, RIBY = 25.0, 2.5
P0 = json.load(open("embrace_best_1.json"))["p"]
p = dict(P0, H=H, yg=YG)
json.dump(dict(p=p), open("embrace_gon.json", "w"), indent=1)
ang = lambda s: np.degrees(s / 2 / R)
W = np.array([(1 - i / 12 - j / 12, i / 12, j / 12) for i in range(13) for j in range(13 - i)])


def run(p, full=False):
    em.setp(p)
    T = fe.trace(p)
    st = em.state(p, T[:, 1], T[:, 2])
    tip = em.chain(p, st["phi"], st["th"])[2]
    n = int(np.argmax(tip[:, 0] <= 2.0))
    poses = [(st["P"], st["th"], i) for i in np.linspace(0, n, 40).astype(int)]
    hits, out, keep = set(), [], None
    for i in np.linspace(0, n, 16).astype(int):
        hits |= evalgrip.collisions(*em.mesh(p, st["P"], st["th"], i))
    for D in (40, 50, 60, 70, 80):
        for Tm in ((1, 2, 3) if full else (2,)):
            r = em.embrace(p, D, T, Tmax=Tm)
            q = r["q"]; s1 = em.state(p, q[:1], q[1:]); poses.append((s1["P"], s1["th"], 0))
            hits |= evalgrip.collisions(*em.mesh(p, s1["P"], s1["th"], 0))
            out.append((D, Tm, r))
            if D == 60 and Tm == 2:
                keep = s1
    return T, st, tip, n, poses, hits, out, keep


T, st, tip, n, poses, hits, out, keep = run(p, True)
print(f"s {T[n,0]:.1f} day {T[n,0]/2:.1f} goc {ang(T[n,0]):.0f} phi {np.degrees(st['phi'][n]):.0f} rho {np.degrees(st['th'][n]-st['phi'][n]):.0f} sau {-tip[:n+1,1].min():.1f} va cham {sorted(hits)}")
print("MV", fe.mv_geo(p, T))
print("cap tu E toi diem dan khi phang", np.hypot(P0['gy'] + 3 * P0['b'] - YG, H))
i0 = int(np.argmin(abs(T[:, 0] - HOME)))
print(f"home phi {np.degrees(st['phi'][i0]):.1f} rho {np.degrees(st['th'][i0]-st['phi'][i0]):.1f} goc {ang(T[i0,0]):.0f} khoang 2 dau {2*tip[i0,0]:.0f}")
for D, Tm, r in out:
    print(f" D{D} T{Tm}: F {r['F2']:.2f} goc {ang(r['s_end']):.0f} wrap {r['wrap']:.0f} hook {r['hook']} nc {r['nc']}")
pts = []
for P, th, i in poses:
    V, Tr, lab = em.mesh(p, P, th, i)
    k = [a for a, l in enumerate(lab) if l != "center"]
    pts.append(np.einsum("kw,nwd->nkd", W, V[Tr[k]]).reshape(-1, 3))
pts = np.vstack(pts)
print("z max vat lieu", pts[:, 2].max(), "khe toi day vo", FL0 - pts[:, 2].max())
m = (pts[:, 2] > .2) & (pts[:, 2] < FL0) & (np.abs(pts[:, 0]) < RIBX + 1)
print("khe gan-tam", (np.abs(pts[m, 1]) - RIBY).min())


def cc(P, th, i):
    V, Tr, lab = em.mesh(p, P, th, i)
    k = [a for a, l in enumerate(lab) if not l.startswith("strip")]
    q = np.einsum("kw,nwd->nkd", W, V[Tr[k]]).reshape(-1, 3)
    e = np.array([0, P["E"][i, 1], P["E"][i, 2]])
    c = e + np.linspace(.02, 1, 60)[:, None] * (np.array([0, YG, H]) - e)
    return np.linalg.norm(q[:, None] - c[None], axis=2).min()


print("khe cap-tam", min(cc(*x) for x in poses[::3]))
print("Sai so lap con lan:")
for dH, dy in ((-3, 0), (-2, 0), (3, 0), (0, -3), (0, 3), (-2, 3), (-2, -3)):
    q = dict(p, H=H + dH, yg=YG + dy)
    a = run(q)
    print(f" H={H+dH} yg={YG+dy}: s {a[0][a[3],0]:.1f} va cham {sorted(a[5])} " + " ".join(f"D{D}:{r['wrap']:.0f}/{r['F2']:.2f}" for D, _, r in a[6]))
em.setp(p)


# ---------- hinh
def tangent_pt(P, c, r, side):
    d = np.array(c) - P; L = np.linalg.norm(d); a = np.arctan2(d[1], d[0]); b = np.arcsin(r / L)
    t = np.sqrt(L * L - r * r)
    return [P + t * np.array([np.cos(a + s * b), np.sin(a + s * b)]) for s in (1, -1)][side]


def cable_yz(E):
    """2 nhanh day trong mat yz, tu E qua con lan toi tang."""
    Pp = np.array([E[1], E[2]]); c1 = np.array((RY, RZ)); c2 = np.array((0, ZD))
    a = max((tangent_pt(Pp, c1, RR, s) for s in (0, 1)), key=lambda q: q[0])
    d = c2 - c1; L = np.linalg.norm(d); u = d / L
    nrm = np.array([-u[1], u[0]])
    if nrm[1] < 0:
        nrm = -nrm
    al = np.arcsin((R - RR) / L)
    nn = nrm * np.cos(al) - u * np.sin(al)
    p1 = c1 + RR * nn; p2 = c2 + R * nn
    plus = np.array([Pp, a, p1, p2])
    Pm = np.array([-E[1], E[2]]); c1m = np.array((-RY, RZ))
    am = min((tangent_pt(Pm, c1m, RR, s) for s in (0, 1)), key=lambda q: q[0])
    minus = np.array([Pm, am, (-RY, RZ + RR), (0, ZD - R)])
    return plus, minus


def cuboid(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    return [v[[0, 1, 3, 2]], v[[4, 5, 7, 6]], v[[0, 1, 5, 4]], v[[2, 3, 7, 6]], v[[0, 2, 6, 4]], v[[1, 3, 7, 5]]]


def draw3d(ax, P, th, i):
    V, Tr, lab = em.mesh(p, P, th, i)
    cm = dict(c="#90caf9", t="#bbdefb", s="#e3f2fd", A="#c5cae9", K="#a5d6a7", p="#ffcc80", d="#fb8c00")
    ax.add_collection3d(Poly3DCollection(V[Tr], facecolors=[cm.get(l[0], "#c5cae9") for l in lab], edgecolors="#555555", linewidths=.2, alpha=.95))
    for bx, c, al in ((cuboid(HX0, HX1, -HY, HY, FL0, TOP1), "#78909c", .9), (cuboid(-RIBX, RIBX, -RIBY, RIBY, 0, FL0), "#546e7a", 1),
                      (cuboid(-20, 20, -20, 20, TOP1, TOP1 + 5), "#37474f", 1)):
        ax.add_collection3d(Poly3DCollection(bx, facecolors=c, edgecolors="#263238", linewidths=.5, alpha=al))
    E = P["E"][i]
    for sg in (1, -1):
        ax.plot([0, 0], [sg * E[1], sg * YG], [E[2], H], color="#00897b", lw=1.6)
    ax.set_xlim(-80, 80); ax.set_ylim(-60, 60); ax.set_zlim(-70, 70)
    ax.set_box_aspect((160, 120, 140), zoom=1.3); ax.view_init(14, -58); ax.set_axis_off()


def rect(ax, x0, y0, w, h, fc, z=4, ec="#333333", al=1, lw=1):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=lw, zorder=z, alpha=al))


def fillp(ax, u, v):
    V, Tr, lab = em.mesh(p, keep["P"], keep["th"], 0)
    for t in Tr:
        q = V[t][:, [u, v]]
        ax.fill(q[:, 0], q[:, 1], fc="#f28e2b", ec="#f28e2b", alpha=.45, lw=1.6, zorder=1)  # lw>0: tam nam canh van thay


def dim(ax, a, b, t, off=(1.5, 0), ha="left"):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="<|-|>", color="#555555", lw=.7, shrinkA=0, shrinkB=0))
    ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], t, fontsize=10, ha=ha, va="center")


LN = dict(arrowstyle="-", color="#555555", lw=.6)
fig = plt.figure(figsize=(17, 9))
a0 = fig.add_axes([-.01, .0, .36, .92], projection="3d")
draw3d(a0, keep["P"], keep["th"], 0)
fig.text(.02, .91, "Tư thế ôm D = 60", fontsize=13)
a1 = fig.add_axes([.34, .03, .34, .90]); a2 = fig.add_axes([.67, .03, .33, .90])
# mat cat yz
ax = a1
fillp(ax, 1, 2)
ax.plot([-38.7, 38.7], [0, 0], color="#888888", lw=2, zorder=2)
rect(ax, -RIBY, 3, 2 * RIBY, FL0 - 3, "#90a4ae")
rect(ax, -HY, FL0, 2 * HY, TOP1 - FL0, "#eceff1", z=2)
rect(ax, -HY + 2, FL1, 2 * HY - 4, TOP0 - FL1, "white", z=2, ec="none")
rect(ax, SY0, ZD - SZ / 2, SY1 - SY0, SZ, "#cfd8dc", z=3, ec="#607d8b")
ax.text(21, ZD + 6, "Servo", fontsize=10, ha="center", va="center", zorder=8)
for sg in (1, -1):
    ax.add_patch(Circle((sg * RY, RZ), RR, fc="#fff3e0", ec="#333333", zorder=6))
ax.add_patch(Circle((0, ZD), R, fc="#ffe0b2", ec="#333333", zorder=6)); ax.plot(0, ZD, "+", color="k", zorder=8)
for E, lw, ls in ((keep["P"]["E"][0], 1.6, "-"), (np.array([0, P0["gy"] + 3 * P0["b"], 0]), .8, "--")):
    for br in cable_yz(E):
        ax.plot(br[:, 0], br[:, 1], color="#00897b", lw=lw, ls=ls, zorder=7)
ax.annotate("tang Ø20", (-7, ZD + 7), xytext=(-30, 50), fontsize=10, zorder=9, arrowprops=LN)
ax.annotate("con lăn Ø9\ny = ±20, z = 30", (-RY - 3, RZ - 3), xytext=(-76, 12), fontsize=10, arrowprops=LN)
ax.annotate("gân 50×5", (RIBY, 15), xytext=(44, 12), fontsize=10, arrowprops=LN)
dim(ax, (-HY, 72), (HY, 72), "72", off=(0, 3), ha="center")
ax.plot([-HY, -HY], [TOP1, 74], color="#555555", lw=.4); ax.plot([HY, HY], [TOP1, 74], color="#555555", lw=.4)
dim(ax, (66, 0), (66, FL0), "27"); dim(ax, (66, FL0), (66, TOP1), "34")
for z in (0, FL0, TOP1):
    ax.plot([HY if z else 39, 68], [z, z], color="#555555", lw=.4)
ax.set_title("Mặt cắt yz tại x = 0", fontsize=13, loc="left")
ax.set_xlim(-78, 78); ax.set_ylim(-62, 84)
# mat xz
ax = a2
fillp(ax, 0, 2)
ax.plot([-77.7, 77.7], [0, 0], color="#888888", lw=2, zorder=2)
ax.add_patch(Circle((0, -31), 30, fc="#dddddd", ec="#999999", zorder=0))
ax.text(0, -33, "vật D = 60", ha="center", fontsize=10)
rect(ax, -30, 0, 60, 3, "#607d8b")
rect(ax, -RIBX, 3, 2 * RIBX, FL0 - 3, "#90a4ae")
rect(ax, HX0, FL0, HX1 - HX0, TOP1 - FL0, "#eceff1", z=2)
rect(ax, HX0 + 2, FL1, HX1 - HX0 - 4, TOP0 - FL1, "white", z=2, ec="none")
rect(ax, SX0, ZD - SZ / 2, SX1 - SX0, SZ, "#cfd8dc", z=3, ec="#607d8b")
ax.text((SX0 + SX1) / 2, ZD, "Servo", ha="center", va="center", fontsize=10, zorder=8)
rect(ax, -4, ZD - R, 8, 2 * R, "#ffe0b2", z=5)
ax.plot([4, SX0], [ZD, ZD], color="#333333", lw=3, zorder=5)
rect(ax, -21, FL1 + 3, 15, 22, "#dcedc8", z=3, ec="#7cb342")
ax.text(-13.5, FL1 + 14, "mạch", ha="center", va="center", fontsize=9, zorder=8)
rect(ax, -20, TOP1, 40, 5, "#546e7a")
ax.text(0, TOP1 + 8.5, "mặt bích tay máy, tâm trùng trục gripper", ha="center", fontsize=10, zorder=8, backgroundcolor="white")
dim(ax, (HX0, 78), (HX1, 78), "68", off=(0, 3), ha="center")
ax.plot([HX0, HX0], [TOP1, 80], color="#555555", lw=.4); ax.plot([HX1, HX1], [TOP1, 80], color="#555555", lw=.4)
dim(ax, (70, 0), (70, TOP1), "61")
ax.plot([HX1, 72], [TOP1, TOP1], color="#555555", lw=.4); ax.plot([66, 72], [0, 0], color="#555555", lw=.4)
ax.set_title("Nhìn dọc trục y", fontsize=13, loc="left")
ax.set_xlim(-82, 82); ax.set_ylim(-62, 90)
for ax in (a1, a2):
    ax.set_aspect("equal"); ax.axis("off")
fig.suptitle("Gripper gọn, đơn vị mm. Màu cam là tư thế ôm D = 60, nét đứt là cáp khi tấm phẳng", fontsize=14, x=.02, y=.985, ha="left")
fig.savefig("gripper_gon.png", dpi=125, facecolor="white")

idx = list(np.linspace(i0, n, 30).astype(int))
seq = [i0] * 4 + idx + [n] * 6 + idx[::-1]
f3 = plt.figure(figsize=(6.4, 5.4)); a3 = f3.add_axes([0, 0, 1, 1], projection="3d")
info = f3.text(.5, .94, "", ha="center", fontsize=11)


def upd(k):
    i = seq[k]; a3.cla(); draw3d(a3, st["P"], st["th"], i)
    info.set_text("Servo quay %.0f° | đốt gốc %.0f°" % (ang(T[i, 0]), np.degrees(st["phi"][i])))


animation.FuncAnimation(f3, upd, frames=len(seq)).save("gripper_gon.gif", writer="pillow", fps=12, dpi=85)
print("Da luu")
