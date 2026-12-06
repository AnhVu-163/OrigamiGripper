"""Mo phong chot khoa 2 tam giac ADE va A1D1E1 (van + lo tren Part6, phien ban che tao).
Dung: python khoa_tam_giac.py [file.json]        mac dinh: che_tao.json
Xuat: khoa_tam_giac.png, khoa_tam_giac.gif, log ra man hinh.

Hinh hoc van lay tu finalDesign/Part6.STEP (Fillet4/Fillet6, Mirror5[1]/[2]):
  van day 3 mm vuong goc mat tam, nho 18 mm ve phia vat; lo O3 tam (x = -12,7; z = -15) trong mat phang tam ADE.
  Van tam x<0 o y = 26,4..29,4; van tam x>0 o y = 23,4..26,4 -> 2 van ap sat nhau, chot xuyen 2 lo.
Truc lo song song nep DE; nep DE luon vuong goc truc x, nen 2 lo trung nhau khi tam lo nam tren mat x = 0,
tuc goc gap nep DE = theta*. Cam chot = rang buoc theta_DE = theta* -> co cau con 1 bac tu do (do cap dieu khien).
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from scipy.optimize import brentq
import core, embrace as em, finalize_embrace as fe

sys.stdout.reconfigure(encoding="utf-8")
fn = sys.argv[1] if len(sys.argv) > 1 else "che_tao.json"
p = json.load(open(fn, encoding="utf-8"))["p"]
em.setp(p)
d = np.degrees
FOLD_MAX = np.radians(135)          # gioi han gap ban le / va cham tam

# ---- van (toa do tam phang, goc phan tu x<0 y>0; z am = phia vat) ----
VAN = np.array([(-19.2, 0), (-15.2, -4), (-15.2, -17), (-14.2, -18), (-11.2, -18), (-10.2, -17), (-10.2, -2), (-8.2, 0)])
LO = np.array([-12.7, -15.0]); R_LO = 1.5
Y_VAN = {(1, 1): (26.4, 29.4), (-1, 1): (23.4, 26.4), (1, -1): (-29.4, -26.4), (-1, -1): (-26.4, -23.4)}
F0 = core.flat(p)


def khung(A, D, E):
    ex = (E - D) / np.linalg.norm(E - D, axis=-1, keepdims=True)
    ez = np.cross(ex, A - D); ez /= np.linalg.norm(ez, axis=-1, keepdims=True)
    return ex, np.cross(ez, ex), ez


def bien_doi(P, sx, sy, pts):
    """Diem cung tren tam ADE (goc phan tu sx, sy) tu tam phang -> tu the P (1 tu the)."""
    m = np.array([sx, sy, 1.0])
    f = [F0[k] * m for k in "ADE"]
    q = [P[k] * m for k in "ADE"]
    e0, e1 = khung(*f), khung(*q)
    r = pts - f[1]
    c = np.stack([(r * e).sum(-1) for e in e0], -1)
    return q[1] + c[..., :1] * e1[0] + c[..., 1:2] * e1[1] + c[..., 2:3] * e1[2]


def tam_lo(P, sx=1, sy=1):
    y0, y1 = Y_VAN[(sx, sy)]
    return bien_doi(P, sx, sy, np.array([[LO[0] * sx, (y0 + y1) / 2, LO[1]]]))


# ---- theta*: goc nep DE de tam lo nam tren mat x = 0 ----
def hx_theo_goc(th):        # quay quanh DE (x = -gx) so voi dai keo
    u = LO[0] + p["gx"]
    return -p["gx"] + u * np.cos(th) - LO[1] * np.sin(th)


TH = brentq(hx_theo_goc, 0.0, np.radians(89))
print(f"theta* (goc nep DE khi 2 lo trung nhau) = {d(TH):.2f} deg -> 2 tam giac hop goc {2 * d(TH):.1f} deg")


def goc_DE(t1, psi, br=-1):
    P, phi, ok = core.pose(p, t1, psi, branch=br)
    return core.folds(P, np.atleast_1d(t1), np.atleast_1d(psi), phi)["DE"], ok


# ---- duong gap khi co chot (nhanh chinh: A di xuong) ----
t1g = np.radians(np.arange(-20, 130.01, 0.25))
psi_c = []
for t in t1g:
    g = lambda ps: goc_DE(t, ps)[0][0] - TH
    a, b = t - np.radians(85), t - np.radians(15)
    psi_c.append(brentq(g, a, b) if g(a) * g(b) < 0 else np.nan)
psi_c = np.array(psi_c)
m = np.isfinite(psi_c)
t1c, psi_c = t1g[m], psi_c[m]
stc = em.state(p, t1c, psi_c)
sc, phic, thc, Ec = stc["s"], stc["phi"], stc["th"], stc["E"]
_, Bc, Tc = em.chain(p, phic, thc)
i_nghi = int(np.argmin(Ec))                                    # tu the nghi (cap chung)
cham = np.nonzero((Tc[:, 0] <= 0) & (np.arange(len(sc)) > i_nghi))[0]
i_cuoi = cham[0] if len(cham) else int(np.argmax(sc))
lv = slice(i_nghi, i_cuoi + 1)                                 # hanh trinh lam viec
s_c = sc[lv] - sc[i_nghi]                                      # do rut cap tinh tu tu the nghi
print(f"Tu the nghi (cap chung, nang luong nho nhat): t1 {d(t1c[i_nghi]):.1f}, psi {d(psi_c[i_nghi]):.1f}, "
      f"phi {d(phic[i_nghi]):.1f}, theta {d(thc[i_nghi]):.1f} deg, khe dau ngon {2 * Tc[i_nghi, 0]:.1f} mm, U = {Ec[i_nghi]:.2f} k")
print(f"Hanh trinh lam viec: rut them {s_c[-1]:.1f} mm cap toi khi 2 dau ngon cham; phi {d(phic[lv]).min():.1f} .. {d(phic[lv]).max():.1f} deg")
print(f"theta_DG tren duong co chot: {d(t1c - psi_c).min():.2f} .. {d(t1c - psi_c).max():.2f} deg (gan nhu khong doi)")
print(f"phi nho nhat tren toan nhanh chinh (moi t1): {d(phic).min():.1f} deg  -> ngon khong the lat len (phi < 0)")

# ---- duong gap tu do (thiet ke, chua chot) de so sanh ----
Tf = fe.trace(p)
stf = em.state(p, Tf[:, 1], Tf[:, 2])
_, Bf, Tpf = em.chain(p, stf["phi"], stf["th"])
nf = int(np.argmax(Tpf[:, 0] <= 0)) + 1 if (Tpf[:, 0] <= 0).any() else len(Tf)
sf, phif, Tpf = Tf[:nf, 0], stf["phi"][:nf], Tpf[:nf]


# ---- khoang cach toi diem re nhanh doc duong gap ----
def tach_nhanh(t1, psi):
    """2Z: khoang cach 2 nghiem dinh A (mm); d_rho: goc giua 2 nghiem rho cua dinh B (deg).
    Hai nghiem trung nhau (= 0) la diem re nhanh: tai do ket cau co the truot sang nhanh sai."""
    gx, gy, a, b = p["gx"], p["gy"], p["a"], p["b"]
    cx, l = gx + a, np.hypot(a, b)
    P, phi, ok = core.pose(p, t1, psi)
    C = np.array([-cx, gy, 0.0])
    ex = (P["D"] - C) / l; CE = P["E"] - C
    i = (ex * CE).sum(1); j = np.linalg.norm(CE - i[:, None] * ex, axis=1)
    X = (2 * b) ** 2 / (2 * l)
    Y = ((2 * b) ** 2 - l ** 2 + i ** 2 + j ** 2 - 2 * i * X) / (2 * j)
    Z = np.sqrt(np.maximum((2 * b) ** 2 - X ** 2 - Y ** 2, 0))
    gam = em.G["gam"]
    e = (P["A"] - P["B"]) / l
    ck = (-a * np.cos(gam) + b * np.sin(gam)) / l
    rr = -(ck - e[:, 1] * np.sin(gam)) / np.cos(gam) / np.maximum(np.hypot(e[:, 0], e[:, 2]), 1e-12)
    return 2 * Z, d(2 * np.arccos(np.clip(np.abs(rr), 0, 1)))


zf, rf = tach_nhanh(Tf[:nf, 1], Tf[:nf, 2])
zc, rc = tach_nhanh(t1c[lv], psi_c[lv])
print(f"\nKhoang cach toi diem re nhanh (nho nhat tren hanh trinh):")
print(f"  tu do  : dinh A {zf.min():.2f} mm, dinh B (rho) {rf.min():.1f} deg  (= 0 tai tam phang -> co the gap sai)")
print(f"  co chot: dinh A {zc.min():.1f} mm, dinh B (rho) {rc.min():.1f} deg  (khong bao gio ve 0)")
print(f"Khe dau ngon lon nhat tren ca duong co chot (ke ca khi banh ngon ra): {2 * Tc[:, 0].max():.1f} mm")

# ================= hinh =================
CM = dict(center="#9e9e9e", trap="#9ecae1", strip="#6baed6", ABC="#c6dbef", ACD="#c6dbef", ADE="#fdd0a2",
          K="#a1d99b", prox="#fdae6b", dist="#e6550d")
MV = dict(CI="V", DG="M", CC="M", AC="M", AD="V", CD="M", DE="M", BC="M", AB="V", BX="M", BB="M")
C_NEP = dict(M="#d7191c", V="#2c7bb6")


def tam_3d(i):
    """Cac tam (da giac nguyen, khong chia tam giac) va cac nep cua tu the i tren duong co chot."""
    P = {k: stc["P"][k][i] for k in "ABCDE"}
    th = thc[i]
    uD = np.array([-np.cos(th), 0, -np.sin(th)])
    P["X"] = em.Xpt({"B": stc["P"]["B"][i:i + 1]}, np.array([th]))[0]
    P["L"] = P["B"] + p["lf"] * uD + np.array([0, p["wt"] - P["B"][1], 0])
    V = lambda n, sx=1, sy=1: (n, sx, sy)
    pos = lambda k: P[k[0]] * np.array([k[1], k[2], 1])
    tam = [([V("C"), V("C", -1), V("C", -1, -1), V("C", 1, -1)], "center")]
    for sy in (1, -1):
        tam += [([V("C", 1, sy), V("D", 1, sy), V("D", -1, sy), V("C", -1, sy)], "trap"),
                ([V("D", 1, sy), V("E", 1, sy), V("E", -1, sy), V("D", -1, sy)], "strip")]
        for sx in (1, -1):
            tam += [([V("A", sx, sy), V("B", sx, sy), V("C", sx, sy)], "ABC"), ([V("A", sx, sy), V("C", sx, sy), V("D", sx, sy)], "ACD"),
                    ([V("A", sx, sy), V("D", sx, sy), V("E", sx, sy)], "ADE"), ([V("B", sx, sy), V("A", sx, sy), V("X", sx, sy)], "K")]
    for sx in (1, -1):
        tam += [([V("C", sx, 1), V("B", sx, 1), V("B", sx, -1), V("C", sx, -1)], "prox"),
                ([V("B", sx, 1), V("X", sx, 1), V("L", sx, 1), V("L", sx, -1), V("X", sx, -1), V("B", sx, -1)], "dist")]
    dem = {}
    for vs, _ in tam:
        for j in range(len(vs)):
            e = tuple(sorted((vs[j], vs[(j + 1) % len(vs)])))
            dem[e] = dem.get(e, 0) + 1
    nep = []
    for (u, v), n in dem.items():
        if n != 2:
            nep.append((pos(u), pos(v), "#000000"))          # canh bien (duong cat): vien den
            continue
        if u[0] == v[0]:
            ten = {"C": "CI" if u[1] != v[1] else "CC", "D": "DG", "B": "BB"}[u[0]]
        else:
            ten = "".join(sorted(u[0] + v[0]))
        nep.append((pos(u), pos(v), C_NEP[MV[ten]]))
    return [np.array([pos(k) for k in vs]) for vs, _ in tam], [CM[l] for _, l in tam], nep


def tam_giac_hoa(polys):
    """Chia moi da giac thanh tam giac (quat) -> mang (n, 3, 3)."""
    return np.array([[q[0], q[j], q[j + 1]] for q in polys for j in range(1, len(q) - 1)])


def bi_che(pts, tri, v, eps=0.4):
    """pts (m,3): diem nao bi tam giac tri che khi nhin theo huong v (chieu song song, Moller-Trumbore)."""
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(v, e2); det = (e1 * h).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s_ = pts[:, None, :] - v0[None]
    u = (s_ * h[None]).sum(2) * inv[None]
    q = np.cross(s_, e1[None])
    w = (q * v).sum(2) * inv[None]
    t = (q * e2[None]).sum(2) * inv[None]
    return ((u >= 0) & (w >= 0) & (u + w <= 1) & (t > eps) & ok[None]).any(1)


def ve_3d(ax, i, tieu_de, elev=-22, azim=-58):
    """Tam to mau nguyen khoi; nep va van: phan nhin thay ve ro, phan bi che ve mo phia sau."""
    P = {k: v[i:i + 1] for k, v in stc["P"].items()}
    poly, mau, nep = tam_3d(i)
    van, van_sy = [], []                                       # cac mat cua 4 van, va phia y cua tung mat
    for (sx, sy), (y0, y1) in Y_VAN.items():
        prof = np.c_[VAN[:, 0] * sx, np.zeros(len(VAN)), VAN[:, 1]]
        a0 = bien_doi(P, sx, sy, prof + [0, y0, 0]); a1 = bien_doi(P, sx, sy, prof + [0, y1, 0])
        van += [a0, a1] + [np.array([a0[j], a0[j + 1], a1[j + 1], a1[j]]) for j in range(len(VAN) - 1)]
        van_sy += [sy] * (len(VAN) + 1)
    chot = []
    for sy in (1, -1):
        y0, y1 = (23.4 - 2, 29.4 + 2) if sy > 0 else (-29.4 - 2, -23.4 + 2)
        chot.append(bien_doi(P, 1, sy, np.array([[LO[0], y0, LO[1]], [LO[0], y1, LO[1]]])))
    e, a_ = np.radians(elev), np.radians(azim)
    v = np.array([np.cos(e) * np.cos(a_), np.cos(e) * np.sin(a_), np.sin(e)])     # huong ve phia nguoi xem
    tri = tam_giac_hoa(list(poly) + van)
    # nep: chia moi nep thanh 12 doan, xet trung diem tung doan
    N = 12
    seg, col = [], []
    for p0, p1, c in nep:
        tt = np.linspace(0, 1, N + 1)
        q = p0 + (p1 - p0) * tt[:, None]
        seg += [q[j:j + 2] for j in range(N)]; col += [c] * N
    seg = np.array(seg)
    an_nep = bi_che(seg.mean(1), tri, v)
    an_van = bi_che(np.array([f.mean(0) for f in van]), tri, v)
    # cap van phia sau (xa nguoi xem hon) luon ve mo
    sy_sau = 1 if v[1] < 0 else -1
    an_van |= np.array(van_sy) == sy_sau
    cs = [np.r_[c.mean(0)] for c in chot]
    ax.computed_zorder = False
    ax.set_proj_type("ortho")
    # 1) phan bi che: ve mo, net dut (tren lop tam de van nhin thay)
    ax.add_collection3d(Poly3DCollection([f for f, h in zip(van, an_van) if h], facecolors="#7b3294", edgecolors="#7b3294",
                                         linewidths=.3, alpha=.3, zorder=3))
    ax.add_collection3d(Line3DCollection(seg[an_nep], colors=np.array(col)[an_nep], linewidths=1.0, alpha=.45,
                                         linestyles=(0, (2, 1.5)), zorder=3))
    # 2) cac tam
    ax.add_collection3d(Poly3DCollection(poly, facecolors=mau, edgecolors="none", alpha=.88, zorder=1))
    # 3) phan nhin thay (ro, phia truoc)
    ax.add_collection3d(Line3DCollection(seg[~an_nep], colors=np.array(col)[~an_nep], linewidths=1.4, zorder=2))
    ax.add_collection3d(Poly3DCollection([f for f, h in zip(van, an_van) if not h], facecolors="#7b3294", edgecolors="#3f007d",
                                         linewidths=.4, alpha=1.0, zorder=5))
    for c, sy in zip(chot, (1, -1)):
        h = np.ones(9) if sy == sy_sau else bi_che(np.linspace(c[0], c[1], 9), tri, v, eps=2.5)
        ax.plot(*c.T, color="k", lw=3.5, solid_capstyle="round", alpha=.35 if h.mean() > .5 else 1, zorder=10 if h.mean() <= .5 else 3)
    ax.set_xlim(-55, 55); ax.set_ylim(-42, 42); ax.set_zlim(-60, 15)
    ax.set_box_aspect((1.3, .9, .9)); ax.view_init(elev, azim); ax.set_axis_off()
    ax.set_title(tieu_de, fontsize=10.5)


fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05])
gs = dict([((0, 0), gs[0, 0:2]), ((0, 1), gs[0, 2:4]), ((0, 2), gs[0, 4:6]), ((1, 0), gs[1, 0:3]), ((1, 1), gs[1, 3:6])])
# (a) co che khoa: mat cat vuong goc nep DE, trong he toa do dai keo (cung bang mau voi hinh 3D)
import matplotlib.patheffects as pe
ax = fig.add_subplot(gs[(0, 0)])
vien = [pe.Stroke(linewidth=6.5, foreground="k"), pe.Normal()]
xe = -6.0 - (26.5 - 6.0)        # mep tam ADE tai y = 27,9 (canh A-E): x = -26,5
for th, kieu in ((0.0, "--"), (TH, "-")):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ve = lambda q: (R @ (np.asarray(q, float) - [-p["gx"], 0]).T).T + [-p["gx"], 0]
    for sx in (1, -1):
        tam = ve([[-p["gx"], 0], [xe, 0]]); van = ve(VAN); lo = ve(LO[None])[0]
        tam[:, 0] *= sx; van[:, 0] *= sx; lo[0] *= sx
        if kieu == "-":
            ax.plot(*tam.T, color=CM["ADE"], lw=4.5, solid_capstyle="butt", path_effects=vien, zorder=4)
            ax.fill(*van.T, fc="#7b3294", ec="#3f007d", lw=1.0, zorder=3)
            ax.add_patch(plt.Circle(lo, R_LO, fc="white", ec="#3f007d", lw=.9, zorder=5))
        else:
            ax.plot(*tam.T, "--", color="0.45", lw=1.4, zorder=1)
            ax.fill(*van.T, fc="#7b3294", ec="#7b3294", alpha=.22, ls="--", lw=.9, zorder=1)
            ax.add_patch(plt.Circle(lo, R_LO, fc="none", ec="#7b3294", lw=.8, ls="--", alpha=.6, zorder=1))
ax.plot(*ve(LO[None])[0] * [0, 1], "o", color="k", ms=7, zorder=6)
ax.plot([-p["gx"], p["gx"]], [0, 0], color=CM["strip"], lw=4.5, solid_capstyle="butt", path_effects=vien, zorder=4)
ax.plot([-p["gx"], p["gx"]], [0, 0], "o", color=C_NEP["M"], ms=6, zorder=6)
ax.text(0, 1.6, "dải kéo", ha="center", fontsize=9)
ax.text(-p["gx"] - 1.2, 1.6, "nếp DE", ha="right", fontsize=8.5, color=C_NEP["M"])
ax.annotate("chốt xuyên 2 lỗ\n(2 tam giác vuông góc)", (0.6, ve(LO[None])[0][1] - 0.6), (5, -27), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=.8))
ax.text(-21, -19, "ADE", fontsize=10, weight="bold", ha="center")
ax.text(21, -19, "A₁D₁E₁", fontsize=10, weight="bold", ha="center")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color="0.45", ls="--", label="tấm phẳng"),
                   Line2D([], [], color=CM["ADE"], lw=4, path_effects=vien, label="đã chốt"),
                   Patch(fc="#7b3294", ec="#3f007d", label="vây")], fontsize=8.5, loc="lower left")
ax.set_aspect("equal"); ax.set_xlim(-30, 30); ax.set_ylim(-30, 6); ax.grid(alpha=.25)
ax.set_xlabel("x (mm)"); ax.set_ylabel("pháp tuyến dải kéo (mm)")
ax.set_title("(a) Mặt cắt qua lỗ chốt", fontsize=10.5)

# (b), (c) 3D co chot, dat canh nhau
ve_3d(fig.add_subplot(gs[(0, 1)], projection="3d"), i_nghi, f"(b) Có chốt, cáp chùng (tư thế nghỉ): φ = {d(phic[i_nghi]):.0f}°")
i_giua = i_nghi + int(np.argmin(np.abs(s_c - 0.7 * s_c[-1])))
ve_3d(fig.add_subplot(gs[(0, 2)], projection="3d"), i_giua, f"(c) Có chốt, rút thêm {s_c[i_giua - i_nghi]:.0f} mm cáp: φ = {d(phic[i_giua]):.0f}°")

# (d) quy dao dau ngon: tu do va co chot
ax = fig.add_subplot(gs[(1, 0)])
ax.plot(Tpf[:, 0], Tpf[:, 1], color="tab:blue", label=f"tự do (khe ban đầu {2 * Tpf[0, 0]:.0f} mm)")
ax.plot(Tc[lv, 0], Tc[lv, 1], color="#7b3294", lw=2.2, label=f"có chốt (khe khi nghỉ {2 * Tc[i_nghi, 0]:.0f} mm)")
ax.plot([0, p["gx"] + p["a"], Bc[i_nghi, 0], Tc[i_nghi, 0]], [0, 0, Bc[i_nghi, 1], Tc[i_nghi, 1]], "-o", color="#7b3294", ms=3, alpha=.6)
ax.plot([0, p["gx"] + p["a"], p["gx"] + 2 * p["a"] + p["lf"]], [0, 0, 0], "--o", color="tab:blue", ms=3, alpha=.5)
ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(fontsize=9, loc="upper left")
ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
ax.set_title("(d) Quỹ đạo đầu ngón: tự do và có chốt (mặt cắt giữa ngón)", fontsize=10.5)

# (e) tu the ngon tai nhieu vi tri tren duong co chot
ax = fig.add_subplot(gs[(1, 1)])
idx = np.linspace(i_nghi, i_cuoi, 7).round().astype(int)
cmap = plt.get_cmap("viridis")
for k, i in enumerate(idx):
    c = cmap(k / (len(idx) - 1))
    for sx in (1, -1):
        xs = np.array([p["gx"] + p["a"], Bc[i, 0], Tc[i, 0]]) * sx
        ax.plot(xs, [0, Bc[i, 1], Tc[i, 1]], "-o", color=c, lw=2.2, ms=3.5)
    ax.text(Tc[i, 0] + 1.5, Tc[i, 1] - 1.5, f"{sc[i] - sc[i_nghi]:.0f}", color=c, fontsize=8.5, weight="bold")
for sx in (1, -1):
    ax.plot(Tc[lv, 0] * sx, Tc[lv, 1], ":", color="k", lw=1.2)
ax.plot([-(p["gx"] + p["a"]), p["gx"] + p["a"]], [0, 0], color="k", lw=4)
ax.text(0, 1.5, "tấm giữa", ha="center", fontsize=9)
ax.text(0.01, 0.97, "số = độ rút cáp thêm từ tư thế nghỉ (mm)\nnét chấm: quỹ đạo đầu ngón", transform=ax.transAxes,
        ha="left", va="top", fontsize=9)
ax.set_aspect("equal"); ax.grid(alpha=.3); ax.set_xlim(-52, 52); ax.set_ylim(-55, 8)
ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
ax.set_title("(e) Tư thế ngón và quỹ đạo đầu ngón tại nhiều vị trí (có chốt)", fontsize=10.5)

fig.tight_layout()
fig.savefig("khoa_tam_giac.png", dpi=140, facecolor="white")
print("\nDa luu khoa_tam_giac.png")

# GIF
f2 = plt.figure(figsize=(6.4, 5.4))
a3 = f2.add_axes([0, 0, 1, 0.94], projection="3d")
khung_h = list(range(i_nghi, i_cuoi + 1, 4))
khung_h += khung_h[::-1]


def upd(n):
    a3.cla()
    i = khung_h[n]
    ve_3d(a3, i, f"Có chốt tam giác: rút {sc[i] - sc[i_nghi]:4.1f} mm, φ = {d(phic[i]):.0f}°")


animation.FuncAnimation(f2, upd, frames=len(khung_h)).save("khoa_tam_giac.gif", writer="pillow", fps=12)
print("Da luu khoa_tam_giac.gif")
