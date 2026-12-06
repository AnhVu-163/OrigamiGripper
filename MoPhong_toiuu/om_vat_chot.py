"""Mo phong om vat tru khi CO CHOT khoa vuong goc 2 tam giac ADE - A1D1E1.
Dung: python om_vat_chot.py [file.json]        mac dinh: che_tao.json
Xuat: om_vat_chot.png, om_vat_chot.csv, log ra man hinh.

Co chot: rang buoc theta_DE = theta* -> co cau con 1 bac tu do (tham so u = t1), do cap quyet dinh.
Tu the nghi = cuc tieu nang luong tren duong co chot (cap chung). Khi rut cap, ngon khep doc duong nay;
khi mot dot ngon cham vat (tiep xuc cung), co cau 1 bac tu do bi khoa ngay tai tu the cham.
Can bang cong ao doc u:  dU/du = T ds/du + F dg/du   (g = khoang cach diem tiep xuc toi mat vat)
-> F = (T s' - U') / (-g')  : F la luc kep TONG hai ngon (U, s la cua ca tam), T la luc moi nhanh cap.
Neu T < T_tudo = U'/s' tai tu the cham thi cap chua du luc dua ngon toi vat.
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.optimize import brentq
import core, embrace as em

sys.stdout.reconfigure(encoding="utf-8")
fn = sys.argv[1] if len(sys.argv) > 1 else "che_tao.json"
p = json.load(open(fn, encoding="utf-8"))["p"]
em.setp(p)
d = np.degrees
LO = np.array([-12.7, -15.0])          # tam lo chot trong mat phang tam ADE (giong khoa_tam_giac.py)
CLEAR = 1.0                            # khe giua vat va tam giua (giong embrace)
TS = (1.0, 1.1, 2.0)                   # luc moi nhanh cap (k/mm); 1.1 k/mm ~ 5.5 N (MG90S, 50% momen ket)
DS = (30, 40, 50, 60, 70, 80)


def hx(th):
    u = LO[0] + p["gx"]
    return -p["gx"] + u * np.cos(th) - LO[1] * np.sin(th)


TH = brentq(hx, 0.0, np.radians(89))


def goc_DE(t1, ps):
    P, phi, ok = core.pose(p, np.atleast_1d(t1), np.atleast_1d(ps))
    return core.folds(P, np.atleast_1d(t1), np.atleast_1d(ps), phi)["DE"][0]


# ---- duong co chot, buoc min ----
t1g = np.radians(np.arange(20, 125.0001, 0.02))
ps = np.full_like(t1g, np.nan)
for i, t in enumerate(t1g):
    g = lambda x: goc_DE(t, x) - TH
    a, b = t - np.radians(85), t - np.radians(15)
    try:
        if g(a) * g(b) < 0:
            ps[i] = brentq(g, a, b, xtol=1e-12)
    except Exception:
        pass
m = np.isfinite(ps)
u, ps = t1g[m], ps[m]
st = em.state(p, u, ps)
ok = st["ok"]
u, ps = u[ok], ps[ok]
st = em.state(p, u, ps)
U, s, phi, th = st["E"], st["s"], st["phi"], st["th"]
_, Bp, Tp = em.chain(p, phi, th)
i0 = int(np.argmin(U))                                     # tu the nghi
cham = np.nonzero((Tp[:, 0] <= 0) & (np.arange(len(u)) > i0))[0]
i1 = cham[0] if len(cham) else len(u) - 1
dU, dS = np.gradient(U, u), np.gradient(s, u)
Tfree = np.where(dS > 0, dU / np.where(dS > 0, dS, 1), np.nan)
lv = slice(i0, i1 + 1)
print(f"theta* = {d(TH):.2f} deg; tu the nghi: t1 {d(u[i0]):.1f}, phi {d(phi[i0]):.1f}, theta {d(th[i0]):.1f}, "
      f"khe {2 * Tp[i0, 0]:.1f} mm, U {U[i0]:.2f} k")
print(f"Hanh trinh: rut them {s[i1] - s[i0]:.1f} mm toi khi 2 dau ngon cham; luc cap tu do lon nhat "
      f"{np.nanmax(Tfree[lv]):.3f} k/mm (= {5 * np.nanmax(Tfree[lv]):.2f} N voi k = 5)")

rows = []
for D in DS:
    R = D / 2
    c = np.array([0.0, -(R + CLEAR)])
    d1, d2, q1, q2 = em.dists(p, dict(phi=phi, th=th), c)
    dm = np.minimum(d1, d2)
    r = dict(D=D)
    if 2 * Tp[i0, 0] <= D or dm[i0] < R:
        r["ket_qua"] = "khong dua vat vao duoc (khe khi nghi nho hon D hoac ngon chong lan vat)"
        rows.append(r); print(D, r["ket_qua"]); continue
    k = np.nonzero((dm <= R) & (np.arange(len(u)) >= i0) & (np.arange(len(u)) <= i1))[0]
    if not len(k):
        r["ket_qua"] = "hai dau ngon gap nhau truoc khi cham vat (vat bi nhot)"
        rows.append(r); print(D, r["ket_qua"]); continue
    k = k[0]
    first = 0 if d1[k] <= d2[k] else 1
    gk = (d1 if first == 0 else d2) - R
    dg = np.gradient(gk, u)[k]
    qc = (q1 if first == 0 else q2)[k]
    v = qc - c
    wrap = 2 * abs(d(np.arctan2(v[0], v[1])))
    hook = bool(qc[1] < c[1])
    ds_rest = s[k] - s[i0]
    Fs = {T: (T * dS[k] - dU[k]) / (-dg) if T >= Tfree[k] else np.nan for T in TS}
    r.update(ket_qua="cham", dot="goc" if first == 0 else "ngoai", s_them=ds_rest, phi=d(phi[k]), theta=d(th[k]),
             wrap=wrap, bao_giu=hook, T_tudo=Tfree[k], **{f"F_T{T}": Fs[T] for T in TS},
             beta8=d(ds_rest / 16), beta10=d(ds_rest / 20), idx=k, khe=2 * Tp[k, 0])
    rows.append(r)
    print(f"D {D}: cham dot {r['dot']}, rut them {ds_rest:.1f} mm, phi {r['phi']:.0f}, theta {r['theta']:.0f}, "
          f"goc om {wrap:.0f}, bao giu {hook}, T can toi thieu {Tfree[k]:.2f} k/mm, "
          + ", ".join(f"F(T={T}) {Fs[T]:.2f}" for T in TS) + f", beta r8 {r['beta8']:.0f}, r10 {r['beta10']:.0f}")

with open("om_vat_chot.csv", "w", encoding="utf-8") as f:
    keys = ["D", "ket_qua", "dot", "s_them", "phi", "theta", "wrap", "bao_giu", "T_tudo"] + [f"F_T{T}" for T in TS] + ["beta8", "beta10"]
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

# ---- hinh ----
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
a = ax[0]
for D, col in zip((40, 55, 70), ("tab:blue", "tab:green", "tab:red")):
    R = D / 2; c = np.array([0.0, -(R + CLEAR)])
    d1, d2, _, _ = em.dists(p, dict(phi=phi, th=th), c)
    k = np.nonzero((np.minimum(d1, d2) <= R) & (np.arange(len(u)) >= i0))[0]
    if not len(k):
        continue
    k = k[0]
    a.add_patch(Circle(c, R, fc="none", ec=col, ls="--", lw=1.2))
    for sx in (1, -1):
        xs = np.array([p["gx"] + p["a"], Bp[k, 0], Tp[k, 0]]) * sx
        a.plot(xs, [0, Bp[k, 1], Tp[k, 1]], "-o", color=col, lw=2.5, ms=3, label=f"D = {D} mm" if sx == 1 else None)
for sx in (1, -1):
    a.plot(np.array([p["gx"] + p["a"], Bp[i0, 0], Tp[i0, 0]]) * sx, [0, Bp[i0, 1], Tp[i0, 1]], ":", color="k", lw=1.5,
           label="tư thế nghỉ (có chốt)" if sx == 1 else None)
a.plot([-(p["gx"] + p["a"]), p["gx"] + p["a"]], [0, 0], "k", lw=4)
a.set_aspect("equal"); a.set_xlim(-60, 60); a.set_ylim(-85, 8); a.grid(alpha=.3); a.legend(fontsize=9, loc="lower right")
a.set(xlabel="x (mm)", ylabel="z (mm)", title="(a) Tư thế khi chạm vật, có chốt")
ok_r = [r for r in rows if r["ket_qua"] == "cham"]
a = ax[1]
a.plot([r["D"] for r in ok_r], [r["wrap"] for r in ok_r], "o-", color="tab:purple", label="có chốt")
a.axhline(180, color="r", lw=.8)
a.set(xlabel="Đường kính vật D (mm)", ylabel="Góc ôm (°)", title="(b) Góc ôm khi có chốt (đỏ: 180°)"); a.grid(alpha=.3); a.legend()
a = ax[2]
# F tuyen tinh theo T tai tu the cham: F = aT - b k  (a, b suy tu F o T = 1 va 2 k/mm)
KDO = 0.13                                              # N.mm/rad, do o Muc 6.2
for TN, mk in zip((5.0, 10.0), ("s", "o")):
    FN = [(r["F_T2.0"] - r["F_T1.0"]) * TN - (r["F_T2.0"] - 2 * r["F_T1.0"]) * KDO for r in ok_r]
    a.plot([r["D"] for r in ok_r], FN, mk + "-", label=f"T = {TN:g} N mỗi nhánh")
a.set(xlabel="Đường kính vật D (mm)", ylabel="Lực kẹp tổng F (N), k = 0,13 N·mm/rad",
      title="(c) Lực kẹp tổng hai ngón, có chốt"); a.grid(alpha=.3); a.legend(fontsize=9)
fig.tight_layout(); fig.savefig("om_vat_chot.png", dpi=170)
print("Da luu om_vat_chot.png, om_vat_chot.csv")
