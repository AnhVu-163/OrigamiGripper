"""Do thi hoi tu tien hoa vi phan tu cac log toi uu: python ve_hoi_tu.py
Doc dong 'best [...] J' cua log_*.txt (moi dong = mot the he), ve J tot nhat theo the he.
Xuat: hoi_tu_de.png"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")


def doc(fn):
    J = []
    for ln in open(fn, encoding="utf-8", errors="ignore"):
        m = re.match(r"\s*best \[.*\]\s+(-?\d+(\.\d+)?)\s*$", ln)
        if m:
            J.append(float(m.group(1)))
    return J


fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
for fn, lab in (("log_canbang.txt", "Cân bằng"), ("log_lucmanh.txt", "Lực mạnh"), ("log_momrong.txt", "Mở rộng")):
    J = doc(fn)
    ax[0].plot(range(1, len(J) + 1), J, marker=".", label=f"{lab} ({len(J)} thế hệ)")
ax[0].set_title("(a) Ngón một đốt (popsize 9 × 7 biến = 63 cá thể)")
for fn, lab in (("log_emb1.txt", "Hạt giống 1"), ("log_emb2.txt", "Hạt giống 2")):
    J = doc(fn)
    ax[1].plot(range(1, len(J) + 1), J, marker=".", label=f"{lab}: J cuối = {J[-1]:.3f}")
    print(fn, len(J), J[0], J[-1])
ax[1].set_title("(b) Ngón hai đốt (popsize 8 × 9 biến = 72 cá thể)")
for a in ax:
    a.set_xlabel("Thế hệ")
    a.set_ylabel("J tốt nhất (không thứ nguyên)")
    a.grid(alpha=.3)
    a.legend()
fig.tight_layout()
fig.savefig("hoi_tu_de.png", dpi=200)
print("Da luu hoi_tu_de.png")
