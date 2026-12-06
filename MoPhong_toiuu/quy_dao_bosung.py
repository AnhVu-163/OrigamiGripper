"""Hinh bo sung cho bao cao: goc gap moi nep, nang luong va luc cang cap tu do, goc servo.
Dung: python quy_dao_bosung.py [file.json]      mac dinh: embrace_gon.json
Xuat: bc_goc_gap.png, bc_nang_luong.png, bc_quydao.csv
Luc cang cap tu do tinh theo dinh ly bao: T = dU/ds tai t1 co dinh (sai phan trung tam theo psi).
"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import core, embrace as em, finalize_embrace as fe

sys.stdout.reconfigure(encoding="utf-8")
fn = sys.argv[1] if len(sys.argv) > 1 else "embrace_gon.json"
p = json.load(open(fn, encoding="utf-8"))["p"]
T = fe.trace(p)
s, t1, psi = T[:, 0], T[:, 1], T[:, 2]
st = em.state(p, t1, psi)
Hh, Bp, Tp = em.chain(p, st["phi"], st["th"])
n = int(np.argmax(Tp[:, 0] <= 0)) + 1 if (Tp[:, 0] <= 0).any() else len(s)
s, t1, psi = s[:n], t1[:n], psi[:n]
st = em.state(p, t1, psi)
F = em.folds2(st["P"], t1, psi, st["phi"])

h = 1e-4
a, b = em.state(p, t1, psi + h), em.state(p, t1, psi - h)
Tc = (a["E"] - b["E"]) / (a["s"] - b["s"])          # k/mm

rt = 10.0                                            # ban kinh tang (mm)
beta = np.degrees(s / (2 * rt))

nhom = [("Tấm giữa, dải kéo", ["CI", "DG", "DE"]), ("Module tam giác", ["AC", "AD", "CD", "BC"]),
        ("Ngón", ["CC", "AB", "BX", "BB"])]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for a_, (ten, ks) in zip(ax, nhom):
    for k in ks:
        a_.plot(s, np.degrees(F[k]), label=k.replace("CC", "CC'").replace("BB", "BB'"))
    a_.axhline(0, color="0.6", lw=0.8)
    a_.set(title=ten, xlabel="Độ rút cáp s (mm)"); a_.grid(alpha=.3); a_.legend(fontsize=9)
ax[0].set_ylabel("Góc gấp có dấu (°)")
fig.tight_layout(); fig.savefig("bc_goc_gap.png", dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
ax[0].plot(s, st["E"]); ax[0].set(xlabel="Độ rút cáp s (mm)", ylabel="Năng lượng U (đơn vị k)", title="(a) Năng lượng đàn hồi các nếp")
ax[1].plot(s, Tc); ax[1].set(xlabel="Độ rút cáp s (mm)", ylabel="Lực căng cáp T (k/mm)", title="(b) Lực căng mỗi nhánh cáp, gấp tự do")
sec = ax[1].secondary_yaxis("right", functions=(lambda x: 5 * x, lambda x: x / 5)); sec.set_ylabel("T (N) khi k = 5 N·mm/rad")
ax[2].plot(beta, 2 * Tp[:n, 0], label="Khe 2 đầu ngón")
ax[2].plot(beta, -Tp[:n, 1], label="Độ sâu đầu ngón")
ax[2].set(xlabel="Góc tang β (°) từ tấm phẳng, $r_t$ = 10 mm", ylabel="mm", title="(c) Khe và độ sâu theo góc tang"); ax[2].legend()
for a_ in ax: a_.grid(alpha=.3)
fig.tight_layout(); fig.savefig("bc_nang_luong.png", dpi=150)

np.savetxt("bc_quydao.csv", np.c_[s, beta, st["E"], Tc, *[np.degrees(F[k]) for k in F]], delimiter=",",
           header="s,beta,U,T," + ",".join(F), comments="", fmt="%.4f")
print("s cuoi", s[-1], "beta cuoi", beta[-1])
for i in np.linspace(0, len(s) - 1, 9).astype(int):
    print(f"s={s[i]:5.1f} beta={beta[i]:6.1f} U={st['E'][i]:6.2f} T={Tc[i]:5.3f} " +
          " ".join(f"{k}={np.degrees(F[k][i]):6.1f}" for k in F))
print("Tmax", Tc.max(), "Umax", st["E"].max())
