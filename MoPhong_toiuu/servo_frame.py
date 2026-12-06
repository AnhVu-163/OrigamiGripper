"""Kiem tra H = 60 voi khung 2 tru va ve so do lap servo: python servo_frame.py"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import core, embrace as em, evalgrip
import finalize_embrace as fe

H, R, HOME = 60.0, 10.0, 3.0
PX0, PX1, PY = 12.0, 20.0, 2.5            # tru: |x| 12-20, |y| <= 2.5
p = dict(json.load(open("embrace_best_1.json"))["p"], H=H)
em.setp(p)
T = fe.trace(p)
st = em.state(p, T[:, 1], T[:, 2])
tip = em.chain(p, st["phi"], st["th"])[2]
n = int(np.argmax(tip[:, 0] <= 2.0))
ang = lambda s: np.degrees(s / 2 / R)
print(f"H={H}: s dong {T[n,0]:.1f}, day rut {T[n,0]/2:.1f}, goc tang {ang(T[n,0]):.0f}, phi {np.degrees(st['phi'][n]):.0f}, do sau dau ngon {-tip[:n+1,1].min():.1f}")
print("cap moi nhanh phang", np.hypot(p['gy'] + 3 * p['b'], H))
i0 = int(np.argmin(abs(T[:, 0] - HOME)))
print(f"home s={T[i0,0]:.1f} phi {np.degrees(st['phi'][i0]):.1f} rho {np.degrees(st['th'][i0]-st['phi'][i0]):.1f} khe 2 dau ngon {2*tip[i0,0]:.1f}, goc {ang(T[i0,0]):.0f}")
poses = [(st["P"], st["th"], i) for i in np.linspace(0, n, 40).astype(int)]
hits, rows, keep = set(), {}, None
for i in np.linspace(0, n, 16).astype(int):
    hits |= evalgrip.collisions(*em.mesh(p, st["P"], st["th"], i))
for D in (40, 50, 60, 70, 80):
    o = []
    for Tm in (1, 2, 3):
        r = em.embrace(p, D, T, Tmax=Tm)
        q = r["q"]; s1 = em.state(p, q[:1], q[1:]); poses.append((s1["P"], s1["th"], 0))
        hits |= evalgrip.collisions(*em.mesh(p, s1["P"], s1["th"], 0))
        o.append(f"T{Tm}: F {r['F2']:.2f} s {r['s_end']:.1f} goc {ang(r['s_end']):.0f} wrap {r['wrap']:.0f} hook {r['hook']} nc {r['nc']}")
        if D == 60 and Tm == 2:
            keep = s1
    print(" D", D, " | ".join(o))
print("va cham tam:", sorted(hits))
w = [(i / 12, j / 12) for i in range(13) for j in range(13 - i)]
W = np.array([(1 - u - v, u, v) for u, v in w])
pts = []
for P, th, i in poses:
    V, Tr, lab = em.mesh(p, P, th, i)
    k = [a for a, l in enumerate(lab) if l != "center"]
    pts.append(np.einsum("kw,nwd->nkd", W, V[Tr[k]]).reshape(-1, 3))
pts = np.vstack(pts)
up = pts[pts[:, 2] > .2]
print("z max", up[:, 2].max())
for z0, z1 in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 45)):
    m = (np.abs(up[:, 0]) < PX1 + 2) & (up[:, 2] >= z0) & (up[:, 2] < z1)
    print(f" z {z0}-{z1}: |y| nho nhat {np.abs(up[m,1]).min():.1f}" if m.any() else f" z {z0}-{z1}: trong")
d = np.abs(up[:, 1]) - PY
print("Khe tru-tam nho nhat", d[(np.abs(up[:, 0]) < PX1 + 1) & (np.abs(up[:, 0]) > PX0 - 1)].min())


def cc(P, th, i):
    V, Tr, lab = em.mesh(p, P, th, i)
    k = [a for a, l in enumerate(lab) if not l.startswith("strip")]
    q = np.einsum("kw,nwd->nkd", W, V[Tr[k]]).reshape(-1, 3)
    e = np.array([0, P["E"][i, 1], P["E"][i, 2]])
    c = e + np.linspace(.02, 1, 60)[:, None] * (np.array([0, 0, H]) - e)
    return np.linalg.norm(q[:, None] - c[None], axis=2).min()
print("Khe cap-tam nho nhat", min(cc(*x) for x in poses[::3]))
for i in (0, n):
    E = st["P"]["E"][i]
    print(f" goc cap so voi z tai s={T[i,0]:.0f}: {np.degrees(np.arctan2(E[1], H - E[2])):.0f}")

# ---------- so do
ST = "#333333"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8.6))


def panels(ax, P, th, i, c, u, v, z=1):
    V, Tr, lab = em.mesh(p, P, th, i)
    for t in Tr:
        q = V[t][:, [u, v]]
        ax.fill(q[:, 0], q[:, 1], color=c, alpha=.33, lw=0, zorder=z)


def box(ax, x0, y0, w, h, fc="#cfd8dc", ec=ST, z=4, **k):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=1, zorder=z, **k))


def dimv(ax, x, y0, y1, t):
    ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="<|-|>", color="#555555", lw=.7, shrinkA=0, shrinkB=0))
    ax.text(x + 1.5, (y0 + y1) / 2, t, va="center", fontsize=10)


# mat ben yz
ax = a1
panels(ax, keep["P"], keep["th"], 0, "#f28e2b", 1, 2)
ax.plot([-38.7, 38.7], [0, 0], color="#888888", lw=2, zorder=2)
box(ax, -PY, 0, 2 * PY, H, fc="#b0bec5")
box(ax, -16, H, 32, 4)
box(ax, 0, 68, 20, 40.7, fc="#90a4ae")
ax.text(10, 96, "Servo", ha="center", fontsize=11, zorder=6)
ax.add_patch(Circle((R, 78), R, fc="#ffe0b2", ec=ST, zorder=6)); ax.plot(R, 78, "+", color="k", zorder=7)
ax.text(24, 78, "tang Ø20", fontsize=10.5, va="center")
ax.plot([0, 0], [H, 78], color="#00897b", lw=1.6, zorder=7)
E1 = keep["P"]["E"][0]
for sg in (1, -1):
    ax.plot([sg * E1[1], 0], [E1[2], H], color="#00897b", lw=1.6, zorder=5)
    ax.plot([sg * 38.71, 0], [0, H], color="#00897b", lw=.8, ls="--", zorder=5)
ax.annotate("lỗ dẫn cáp, ống lót PTFE\n(0, 0, 60)", (0, H + 2), xytext=(-68, 92), fontsize=10.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=.6))
ax.annotate("điểm buộc cáp\ngiữa cạnh E–E", (E1[1], E1[2]), xytext=(24, 44), fontsize=10.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=.6))
dimv(ax, 60, 0, H, "60")
ax.plot([20, 62], [H, H], color="#555555", lw=.4); ax.plot([40, 62], [0, 0], color="#555555", lw=.4)
ax.set_title("Nhìn dọc trục x (mặt yz)", fontsize=13, loc="left")
ax.set_xlim(-75, 78); ax.set_ylim(-60, 115)

# mat truoc xz
ax = a2
panels(ax, keep["P"], keep["th"], 0, "#f28e2b", 0, 2)
ax.plot([-77.7, 77.7], [0, 0], color="#888888", lw=2, zorder=2)
ax.add_patch(Circle((0, -31), 30, fc="#dddddd", ec="#999999", zorder=0))
box(ax, -30, 0, 60, 3, fc="#607d8b")
ax.text(0, -33, "vật D = 60", ha="center", fontsize=10)
for sg in (1, -1):
    box(ax, sg * 16 - 4, 3, 8, H - 3, fc="#b0bec5")
box(ax, -25, H, 50, 4)
box(ax, 6, H + 4, 3, 46, fc="#78909c")
box(ax, 9, 68, 38, 40.7, fc="#90a4ae")
ax.text(28, 92, "Servo", ha="center", fontsize=11, zorder=6)
box(ax, -4, 68, 8, 20, fc="#ffe0b2", z=6)
ax.plot([4, 9], [78, 78], color=ST, lw=3, zorder=6)
ax.plot([0, 0], [1, H], color="#00897b", lw=1.6, zorder=3)
ax.plot([0, 0], [H, 68], color="#00897b", lw=1.6, zorder=7)
ax.annotate("2 trụ 8×5 tại x = ±16", (-16, 32), xytext=(-74, 45), fontsize=10.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=.6))
ax.annotate("đế 60×8×3 trên tấm giữa", (-24, 1), xytext=(-74, 22), fontsize=10.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=.6))
ax.annotate("tấm đỡ servo", (7, 100), xytext=(-46, 100), fontsize=10.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=.6))
ax.annotate("mặt bích robot gắn vào đây", (28, 108.7), xytext=(-20, 112), fontsize=10.5, arrowprops=dict(arrowstyle="-", color="#555555", lw=.6))
ax.set_title("Nhìn dọc trục y (mặt xz)", fontsize=13, loc="left")
ax.set_xlim(-82, 82); ax.set_ylim(-68, 118)
for ax in (a1, a2):
    ax.set_aspect("equal"); ax.axis("off")
fig.suptitle("Sơ đồ lắp servo, đơn vị mm. Màu cam là tư thế ôm D = 60, nét đứt là cáp khi tấm phẳng", fontsize=13, x=.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig("om_2dot_servo.png", dpi=130, facecolor="white")
