"""So sanh khe dau ngon do tren anh (tay gap den, MG90S) voi mo phong co chot, theo goc servo.
Dung: python hanh_trinh_servo.py [--rt 5] [--k 0.13]
Doc: ../AnhBaoCao/HanhTrinh_xuly/so_lieu_dau_ngon.csv (toa do diem thap nhat cua hai dau ngon, pixel)
Xuat: hanh_trinh_servo.png, hanh_trinh_servo.csv, he_so_truyen_luc.csv

Ty le anh: khe o goc 0 do lay bang 86 mm (tac gia do tren mau that) -> mm/pixel.
Mo phong: duong co chot (theta_DE = theta*), tu the nghi = cuc tieu nang luong; Delta s = 2 r_t beta
(s la tong do rut hai nhanh, giong eq. gocservo trong luan van).
Luc kep khi cham vat la tuyen tinh theo T: F = a T - b k, a = s'/(-g'), b = U'/(-g') (U theo don vi k).
"""
import sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import core, embrace as em

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--rt", type=float, default=5.0)
ap.add_argument("--k", type=float, default=0.13)
ap.add_argument("--khe0", type=float, default=86.0)
A = ap.parse_args()
p = json.load(open("che_tao.json", encoding="utf-8"))["p"]
em.setp(p)
LO = np.array([-12.7, -15.0]); CLEAR = 1.0


def hx(th):
    return -p["gx"] + (LO[0] + p["gx"]) * np.cos(th) - LO[1] * np.sin(th)


TH = brentq(hx, 0.0, np.radians(89))


def goc_DE(t1, ps):
    P, phi, ok = core.pose(p, np.atleast_1d(t1), np.atleast_1d(ps))
    return core.folds(P, np.atleast_1d(t1), np.atleast_1d(ps), phi)["DE"][0]


t1g = np.radians(np.arange(20, 125.0001, 0.02))
ps = np.full_like(t1g, np.nan)
for i, t in enumerate(t1g):
    g = lambda x: goc_DE(t, x) - TH
    a, b = t - np.radians(85), t - np.radians(15)
    if g(a) * g(b) < 0:
        ps[i] = brentq(g, a, b, xtol=1e-12)
m = np.isfinite(ps); u, ps = t1g[m], ps[m]
st = em.state(p, u, ps); ok = st["ok"]; u, ps = u[ok], ps[ok]
st = em.state(p, u, ps)
U, s, phi, th = st["E"], st["s"], st["phi"], st["th"]
_, Bp, Tp = em.chain(p, phi, th)
i0 = int(np.argmin(U))
cham = np.nonzero((Tp[:, 0] <= 0) & (np.arange(len(u)) > i0))[0]
i1 = cham[0] if len(cham) else len(u) - 1
ds = s[i0:i1 + 1] - s[i0]; khe = 2 * Tp[i0:i1 + 1, 0]
beta_mp = np.degrees(ds / (2 * A.rt))
print(f"Mo phong: khe nghi {khe[0]:.1f} mm, khep kin sau Delta s {ds[-1]:.1f} mm = beta {beta_mp[-1]:.0f} deg (r_t {A.rt})")

d = np.genfromtxt("../AnhBaoCao/HanhTrinh_xuly/so_lieu_dau_ngon.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
px = d["xR_px"] - d["xL_px"]
mmpx = A.khe0 / px[0]
khe_do = np.maximum(px * mmpx, 0)
khe_do[d["beta_deg"] >= 140] = 0.0          # hai dau ngon da cham nhau tren anh
khe_mp = np.interp(d["beta_deg"], beta_mp, khe, right=0.0)
with open("hanh_trinh_servo.csv", "w", encoding="utf-8") as f:
    f.write("beta_deg,Delta_s_mm,khe_do_mm,khe_mp_mm,sai_lech_mm\n")
    for b, kd, km in zip(d["beta_deg"], khe_do, khe_mp):
        f.write(f"{b},{2 * A.rt * np.radians(b):.1f},{kd:.1f},{km:.1f},{kd - km:.1f}\n")
        print(f"beta {b:3d}: Ds {2 * A.rt * np.radians(b):5.1f}, khe do {kd:5.1f}, MP {km:5.1f}")
e = khe_do - khe_mp
print(f"ty le {mmpx:.4f} mm/px; RMSE {np.sqrt(np.mean(e ** 2)):.1f} mm, max |e| {np.max(np.abs(e)):.1f} mm")

# ---- he so truyen luc F = a T - b k ----
dU, dS = np.gradient(U, u), np.gradient(s, u)
rows = []
for D in (40, 50, 60, 70, 80):
    R = D / 2; c = np.array([0.0, -(R + CLEAR)])
    d1, d2, _, _ = em.dists(p, dict(phi=phi, th=th), c)
    dm = np.minimum(d1, d2)
    kk = np.nonzero((dm <= R) & (np.arange(len(u)) >= i0) & (np.arange(len(u)) <= i1))[0][0]
    gk = (d1 if d1[kk] <= d2[kk] else d2) - R
    dg = np.gradient(gk, u)[kk]
    a_, b_ = dS[kk] / -dg, dU[kk] / -dg
    rows.append((D, a_, b_, b_ * A.k, a_ * 5 - b_ * A.k, a_ * 10 - b_ * A.k))
    print(f"D {D}: F = {a_:.3f} T - {b_:.3f} k  -> k={A.k}: T=5 N: {rows[-1][4]:.2f} N, T=10 N: {rows[-1][5]:.2f} N")
with open("he_so_truyen_luc.csv", "w", encoding="utf-8") as f:
    f.write("D_mm,a=F/T,b_k,T_min_N,F_T5_N,F_T10_N\n")
    for r in rows:
        f.write(",".join(f"{v:.3f}" for v in r) + "\n")

fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(beta_mp, khe, "-", color="tab:blue", lw=2, label=f"Mô phỏng có chốt ($r_t$ = {A.rt:g} mm)")
ax.plot(d["beta_deg"], khe_do, "o", color="tab:red", ms=7, label="Đo trên ảnh (tay gắp đen, MG90S)")
ax.set(xlabel="Góc servo β (°)", ylabel="Khe hai đầu ngón (mm)", xlim=(-3, 165), ylim=(-3, 95))
ax2 = ax.secondary_xaxis("top", functions=(lambda b: 2 * A.rt * np.radians(b), lambda x: np.degrees(x / (2 * A.rt))))
ax2.set_xlabel("Độ rút cáp thêm Δs (mm)")
ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig("hanh_trinh_servo.png", dpi=170)
print("Da luu hanh_trinh_servo.png/csv, he_so_truyen_luc.csv")
