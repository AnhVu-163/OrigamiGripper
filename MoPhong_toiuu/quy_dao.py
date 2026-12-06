"""Dong hoc + quy dao dau ngon theo do rut cap s (ngon 2 dot, tua tinh, Mode I).
Dung: python quy_dao.py [file.json] [ten]      mac dinh: embrace_gon.json quy_dao
Xuat: <ten>.csv (bien khop + toa do diem), <ten>.png (hinh tong hop).
Toa do mat cat giua ngon (mat y = 0 cua ngon phai): x ngang tu tam, z (am = huong xuong vat).
"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import core, embrace as em, finalize_embrace as fe

sys.stdout.reconfigure(encoding="utf-8")
fn = sys.argv[1] if len(sys.argv) > 1 else "embrace_gon.json"
ten = sys.argv[2] if len(sys.argv) > 2 else "quy_dao"
p = json.load(open(fn, encoding="utf-8"))["p"]

T = fe.trace(p)                                  # cot: s, t1, psi, phi, gap, E
s, t1, psi, phi = T[:, 0], T[:, 1], T[:, 2], T[:, 3]
st = em.state(p, t1, psi)                        # theta = phi + rho (goc dot ngoai)
th = st["th"]
rho = th - phi
Hh, Bp, Tp = em.chain(p, phi, th)                # ban le C-C', khop B, dau ngon
P = st["P"]
# Cat tai luc 2 dau ngon cham nhau (khe <= 0): sau do 2 ngon xuyen nhau, khong co y nghia vat ly
cham = np.nonzero(Tp[:, 0] <= 0)[0]
n = cham[0] + 1 if len(cham) else len(s)
s, t1, psi, phi, th, rho = s[:n], t1[:n], psi[:n], phi[:n], th[:n], rho[:n]
Hh, Bp, Tp = Hh[:n], Bp[:n], Tp[:n]
P = {k: v[:n] for k, v in P.items()}

# He so khuech dai: dich chuyen dau ngon / do rut cap
dtip = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Tp, axis=0), axis=1))]
amp = np.gradient(dtip, s)
khe = 2 * Tp[:, 0]                               # khoang cach 2 dau ngon (doi xung)

hdr = "s_mm,t1_deg,psi_deg,phi_deg,rho_deg,theta_deg,Bx,Bz,tip_x,tip_z,khe_dau_ngon,quang_duong_tip,khuech_dai,Ex,Ey,Ez,Ax,Ay,Az"
deg = np.degrees
data = np.c_[s, deg(t1), deg(psi), deg(phi), deg(rho), deg(th), Bp, Tp, khe, dtip, amp, P["E"], P["A"]]
np.savetxt(ten + ".csv", data, delimiter=",", header=hdr, comments="", fmt="%.4f")

fig, ax = plt.subplots(2, 2, figsize=(14, 10))
a = ax[0, 0]
for y, lb in ((t1, r"$t_1$ (tấm hình thang, nếp CI)"), (psi, r"$\psi$ (dải kéo D–E)"), (phi, r"$\varphi$ (đốt gốc, nếp CC')"),
              (rho, r"$\rho$ (đốt ngoài so với đốt gốc)"), (th, r"$\theta=\varphi+\rho$ (góc tuyệt đối đốt ngoài)")):
    a.plot(s, deg(y), label=lb)
a.set(xlabel="Độ rút cáp s (mm)", ylabel="Góc (°)", title="(a) Biến khớp theo s"); a.grid(alpha=.3); a.legend(fontsize=10)

a = ax[0, 1]
idx = np.linspace(0, len(s) - 1, 8).astype(int)
cm = plt.cm.viridis(np.linspace(0, 1, len(idx)))
for c, i in zip(cm, idx):
    xs = [0, Hh[i, 0], Bp[i, 0], Tp[i, 0]]
    zs = [0, Hh[i, 1], Bp[i, 1], Tp[i, 1]]
    a.plot(xs, zs, "-o", color=c, ms=3, lw=1.5, label=f"s={s[i]:.1f}")
    a.plot([-x for x in xs], zs, "-o", color=c, ms=3, lw=1.5, alpha=.4)
a.plot(Tp[:, 0], Tp[:, 1], "r-", lw=2, label="quỹ đạo đầu ngón")
a.plot(-Tp[:, 0], Tp[:, 1], "r-", lw=2, alpha=.4)
a.plot(Bp[:, 0], Bp[:, 1], "k--", lw=1, label="quỹ đạo khớp B")
a.set_aspect("equal"); a.grid(alpha=.3); a.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
a.set(xlabel="x (mm)", ylabel="z (mm)", title="(b) Tư thế ngón và quỹ đạo (mặt cắt giữa)")

a = ax[1, 0]
a.plot(s, khe, label="khe hai đầu ngón")
a.plot(s, Tp[:, 1], label="cao độ z đầu ngón")
a.set(xlabel="s (mm)", ylabel="mm", title="(c) Khe và cao độ đầu ngón"); a.grid(alpha=.3); a.legend()

a = ax[1, 1]
a.plot(s, amp)
a.set(xlabel="s (mm)", ylabel="d(quãng đường đầu ngón)/ds", title="(d) Hệ số khuếch đại dịch chuyển"); a.grid(alpha=.3)
fig.suptitle("Động học ngón hai đốt khi rút cáp tự do (phiên bản chế tạo, tựa tĩnh, Δs = 0,25 mm)")
fig.tight_layout(); fig.savefig(ten + ".png", dpi=130)

print(f"Thiet ke {fn}: {len(s)} buoc, s = {s[0]:.2f} .. {s[-1]:.2f} mm")
print(" s(mm)  t1    psi   phi   rho  theta |  tip_x   tip_z   khe   khuech_dai")
for i in np.linspace(0, len(s) - 1, 12).astype(int):
    print(f"{s[i]:6.2f} {deg(t1[i]):5.1f} {deg(psi[i]):5.1f} {deg(phi[i]):5.1f} {deg(rho[i]):5.1f} {deg(th[i]):5.1f} |"
          f" {Tp[i,0]:6.1f} {Tp[i,1]:7.1f} {khe[i]:6.1f} {amp[i]:6.2f}")
print(f"Quang duong dau ngon: {dtip[-1]:.1f} mm / rut cap {s[-1]-s[0]:.1f} mm  (trung binh x{dtip[-1]/(s[-1]-s[0]):.2f})")
print("Da ghi", ten + ".csv", ten + ".png")
