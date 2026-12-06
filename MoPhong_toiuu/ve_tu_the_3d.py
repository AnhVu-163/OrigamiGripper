"""Tu the 3D cua tam gap o ba muc rut cap, kem cap va chieu chuyen dong: python ve_tu_the_3d.py [che_tao.json]
Xuat: tu_the_3d.png (hinh cho Chuong 3 bao cao)."""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import core, embrace as em, finalize_embrace as fe

sys.stdout.reconfigure(encoding="utf-8")
fn = sys.argv[1] if len(sys.argv) > 1 else "che_tao.json"
p = json.load(open(fn, encoding="utf-8"))["p"]
em.setp(p)
T = fe.trace(p)
s = T[:, 0]
st = em.state(p, T[:, 1], T[:, 2])
yg, H = p.get("yg", 0.0), p["H"]
CM = dict(p="#fdae6b", d="#e6550d", K="#a1d99b")

fig = plt.figure(figsize=(16, 5.6))
for k, sv in enumerate((0.25, 20.0, 40.0, 48.0)):
    i = int(np.argmin(abs(s - sv)))
    V, Tt, lab = em.mesh(p, st["P"], st["th"], i)
    ax = fig.add_subplot(1, 4, k + 1, projection="3d")
    ax.add_collection3d(Poly3DCollection(V[Tt], facecolors=[CM.get(l[0], "#9ecae1") for l in lab],
                                         edgecolors="k", linewidths=.25, alpha=.85))
    E = st["P"]["E"][i]
    for sy in (1, -1):                                  # cap: trung diem E-E' -> diem dan cap (0, +-yg, H)
        a = np.array([0.0, sy * E[1], E[2]]); b = np.array([0.0, sy * yg, H])
        ax.plot(*np.c_[a, b], color="crimson", lw=2)
        d = (b - a) / np.linalg.norm(b - a) * 14
        ax.quiver(*a, *d, color="crimson", lw=2, arrow_length_ratio=.35)
        ax.scatter(*b, color="k", s=18)
    ax.set_xlim(-80, 80); ax.set_ylim(-50, 50); ax.set_zlim(-60, 40)
    ax.set_box_aspect((1.6, 1.0, 1.0)); ax.view_init(18, -60)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.set_title("(%s) s = %.0f mm, $t_1$ = %.0f°, $\\varphi$ = %.0f°, $\\rho$ = %.0f°"
                 % ("abcd"[k], s[i], np.degrees(T[i, 1]), np.degrees(st["phi"][i]), np.degrees(st["th"][i] - st["phi"][i])),
                 fontsize=11)
fig.text(.5, .02, "Xanh: tấm giữa, tấm hình thang, dải kéo, module tam giác; cam nhạt: đốt gốc; lục: tấm liên kết K; "
         "cam đậm: đốt ngoài. Đỏ: cáp (mũi tên: chiều lực kéo), chấm đen: điểm dẫn cáp (0, ±$y_g$, H).",
         ha="center", fontsize=11)
fig.tight_layout(rect=(0, .05, 1, 1))
fig.savefig("tu_the_3d.png", dpi=170)
print("Da luu tu_the_3d.png")
