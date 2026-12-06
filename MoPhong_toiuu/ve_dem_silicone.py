"""Hinh dem silicone dau ngon theo kich thuoc CAD (finalDesign/Part6.STEP: Cut-Extrude3 = dot ngoai, Boss-Extrude7 = dem).
Dung: python ve_dem_silicone.py            -> dem_silicone.png
Toa do: x doc ngon (tu tam tam), w ngang ngon, h vuong goc tam (mat tiep xuc vat h = 0, mat sau h = 3).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "hatch.linewidth": 0.6})

# ---- kich thuoc lay tu STEP (mm) ----
T = 3.0                  # day tam PLA
XB, WB = 54.2, 16.18     # B (mep ban le BB', da thu 0.2)
XX, WX = 58.4, 34.32     # X
XL, WL = 78.8, 13.92     # L (mep dau ngon)
CH = 1.3                 # vat mep ban le BB': tu (54.2, h=1.3) toi (55.5, h=0)
XCH = 55.5
# hoc dem (mo ra o mep dau ngon), mat tiep xuc h=0 -> day hoc h=1.5, thanh hoc nghieng (kieu duoi en)
HOC = 1.5
P0 = [(65.5, 14.89), (67.82, 24.9), (XL, WL)]          # bien hoc tai h = 0 (= bien dem)
P1 = [(64.8, 14.97), (67.23, 25.48), (XL, WL)]         # bien hoc tai day h = 1.5
NHO = 1.0                                               # dem nho khoi mat tam
XH, WH = 72.3, (-11.0, 0.0, 11.0)                       # 3 lo con
R1, R2 = 1.75, 2.30                                     # ban kinh lo tai day hoc / mat sau

C_PLA, E_PLA = "#b9c4cf", "#34495e"
C_SIL, E_SIL = "#f4a261", "#b5541b"
DIM = "#444444"


def vn(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


def doixung(q):
    """nua tren (w>0) -> da giac kin doi xung qua truc ngon"""
    return q + [(x, -w) for x, w in q[::-1]]


def hdim(ax, x1, x2, y, txt, y1=None, y2=None, fs=9.5, tpos="above"):
    """kich thuoc ngang tai do cao y; y1, y2: diem goc cua duong gióng"""
    for x, yr in ((x1, y1), (x2, y2)):
        if yr is not None:
            ax.plot([x, x], [yr, y + (0.25 if y > yr else -0.25) * DS], color=DIM, lw=0.6)
    ax.annotate("", (x2, y), (x1, y), arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=8))
    dy = 0.35 * DS if tpos == "above" else -0.35 * DS
    ax.text((x1 + x2) / 2, y + dy, txt, ha="center", va="bottom" if tpos == "above" else "top", fontsize=fs)


def vdim(ax, y1, y2, x, txt, x1=None, x2=None, fs=9.5, side="right"):
    for y, xr in ((y1, x1), (y2, x2)):
        if xr is not None:
            ax.plot([xr, x + (0.25 if x > xr else -0.25) * DS], [y, y], color=DIM, lw=0.6)
    ax.annotate("", (x, y2), (x, y1), arrowprops=dict(arrowstyle="<|-|>", color=DIM, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=8))
    dx = 0.35 * DS if side == "right" else -0.35 * DS
    ax.text(x + dx, (y1 + y2) / 2, txt, ha="left" if side == "right" else "right", va="center", fontsize=fs)


fig = plt.figure(figsize=(15, 4.9))

# ================= (a) hinh chieu mat tiep xuc =================
ax = fig.add_axes([0.0, 0.0, 0.47, 0.93])
V = lambda x: XL - x     # truc doc: dau ngon o duoi (v = 0), ban le o tren
dot = doixung([(XB, WB), (XX, WX), (XL, WL)])
ax.add_patch(Polygon([(w, V(x)) for x, w in dot], fc=C_PLA, ec=E_PLA, lw=1.4, hatch="////", zorder=1))
ax.plot([-WB, WB], [V(XCH), V(XCH)], color=E_PLA, lw=0.7, ls=(0, (6, 3)))      # chan vat mep ban le
dem = doixung(P0)
ax.add_patch(Polygon([(w, V(x)) for x, w in dem], fc=C_SIL, ec=E_SIL, lw=1.6, alpha=0.95, zorder=3))
day = doixung(P1)
ax.add_patch(Polygon([(w, V(x)) for x, w in day], fc="none", ec=E_SIL, lw=0.9, ls=(0, (4, 2.5)), zorder=4))
for w in WH:
    ax.add_patch(Circle((w, V(XH)), R1, fc="none", ec="k", lw=0.9, ls=(0, (3, 2)), zorder=5))
    ax.add_patch(Circle((w, V(XH)), R2, fc="none", ec="k", lw=0.7, ls=(0, (1.5, 1.5)), zorder=5))
ax.plot([-18, 18], [V(XH)] * 2, color="0.35", lw=0.6, ls="-.", zorder=6)
ax.plot([0, 0], [-4, V(XB) + 4], color="0.35", lw=0.6, ls="-.", zorder=6)
# mat cat A-A doc truc ngon
for vv, va in ((V(XB) + 5, "bottom"), (-5, "top")):
    ax.plot([0, 0], [vv, vv + (2.5 if va == "bottom" else -2.5)], color="k", lw=2)
    ax.annotate("", (3.5, vv), (0, vv), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.text(4.2, vv, "A", fontsize=12, weight="bold", va="center")
# kich thuoc
DS = 4.0
ax.text(-WL - 1.2, 0.8, "L", fontsize=11, weight="bold", ha="right")
ax.text(-WX - 1.2, V(XX), "X", fontsize=11, weight="bold", ha="right", va="center")
ax.text(-WB - 1.2, V(XB) + 0.5, "B", fontsize=11, weight="bold", ha="right")
ax.text(0, V(XB) - 3.2, "tấm PLA đốt ngoài (nối tấm K qua nếp BB')", ha="center", va="center", fontsize=9.5,
        color=E_PLA, bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
ax.text(0, V(XH) + 3.6, "đệm silicone (Shore 25)", ha="center", va="bottom", fontsize=10, weight="bold", color="#7a3510")
ax.annotate("3 lỗ côn neo đệm\nØ3,5 → Ø4,6", (11 + R2 * .7, V(XH) - R2 * .7), (29, V(XH) - 4), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=0.8), ha="left", va="center")
ax.annotate("đáy hốc rộng hơn miệng\n(nét đứt, giữ mép đệm)", (-25.6, V(67.23) + 0.3), (-60, 4), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=0.8), va="center")
ax.set_anchor("N"); ax.set_aspect("equal"); ax.set_xlim(-60, 52); ax.set_ylim(-10, V(XB) + 9); ax.axis("off")
fig.text(0.01, 0.955, "(a) Đốt ngoài nhìn từ mặt tiếp xúc vật", fontsize=12, va="bottom")

# ================= (b) mat cat A-A =================
bx = fig.add_axes([0.50, 0.60, 0.49, 0.34])
hc = lambda h: -h     # ve mat tiep xuc vat len tren
tam = [(XB, T), (XB, CH), (XCH, 0), (65.5, 0), (64.8, HOC), (XL, HOC), (XL, T)]
bx.add_patch(Polygon([(x, hc(h)) for x, h in tam], fc=C_PLA, ec=E_PLA, lw=1.2, hatch="////"))
demc = [(65.5, 0), (64.8, HOC), (XL, HOC), (XL, -NHO), (65.5, -NHO)]
bx.add_patch(Polygon([(x, hc(h)) for x, h in demc], fc=C_SIL, ec=E_SIL, lw=1.2, hatch="...."))
lo = [(XH - R1, HOC), (XH + R1, HOC), (XH + R2, T), (XH - R2, T)]
bx.add_patch(Polygon([(x, hc(h)) for x, h in lo], fc="white", ec=E_PLA, lw=1.0))
HM = HOC + (T - HOC) / 2                                 # silicone dien 1/2 chieu sau lo con
RM = R1 + (R2 - R1) / 2
nut = [(XH - R1, HOC), (XH + R1, HOC), (XH + RM, HM), (XH - RM, HM)]
bx.add_patch(Polygon([(x, hc(h)) for x, h in nut], fc=C_SIL, ec=E_SIL, lw=1.0, hatch="...."))
bx.plot([XH, XH], [hc(-1.6), hc(3.6)], color="0.35", lw=0.6, ls="-.")
DS = 1.0
vdim(bx, hc(T), hc(0), XL + 5.2, "3", XL, XL, fs=9)
vdim(bx, hc(0), hc(-NHO), XL + 2.0, "1", XL, XL, fs=9)
vdim(bx, hc(HOC), hc(0), XL + 2.0, "1,5", XL, XL, fs=9)
bx.annotate("đệm silicone Shore 25 (nhô 1 mm)", (72, hc(-0.5)), (70, hc(-2.8)), fontsize=9.5, va="center", arrowprops=dict(arrowstyle="->", lw=0.8))
bx.annotate("thành hốc nghiêng (đuôi én)", (65.15, hc(0.75)), (59.5, hc(-1.7)), fontsize=9.5, va="center", arrowprops=dict(arrowstyle="->", lw=0.8))
bx.annotate("lỗ côn", (XH - 1.6, hc(1.9)), (64.5, hc(4.3)), fontsize=9.5, va="center", ha="right", arrowprops=dict(arrowstyle="->", lw=0.8))
bx.annotate("vát mép tại nếp BB'", (XB + 0.5, hc(0.8)), (XB - 1.5, hc(1.3)), fontsize=9.5, ha="right", va="center", arrowprops=dict(arrowstyle="->", lw=0.8))
bx.text(58, hc(1.5), "PLA", fontsize=9.5, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.5))
bx.text(XB - 1.5, hc(T) + 0.1, "mặt sau (phía cáp) →", fontsize=9, ha="right", va="center", color=E_PLA)
bx.text(XB - 1.5, hc(-0.3), "mặt tiếp xúc vật →", fontsize=9, ha="right", va="center", color=E_PLA)
bx.set_aspect("equal"); bx.set_xlim(XB - 17, XL + 8.5); bx.set_ylim(hc(7.6), hc(-3.4)); bx.axis("off")
fig.text(0.505, 0.955, "(b) Mặt cắt A–A dọc trục ngón (phóng to)", fontsize=12, va="bottom")

# ================= (c) bang thong so =================
cx = fig.add_axes([0.505, 0.0, 0.485, 0.51]); cx.axis("off")
rows = [["Tấm đốt ngoài", "PLA in 3D, dày 3 mm"],
        ["Vật liệu đệm", "silicone, độ cứng Shore 25"],
        ["Đệm (hình lục giác)", "dày 2,5 mm, nhô khỏi mặt tấm 1 mm"],
        ["Hốc đệm", "sâu 1,5 mm, mở ra ở mép đầu ngón; thành hốc nghiêng"],
        ["Lỗ neo", "3 lỗ côn Ø3,5 → Ø4,6"],
        ["Số lượng", "2 đệm (một trên mỗi ngón)"]]
tb = cx.table(cellText=rows, colLabels=["Thành phần", "Thông số"], colWidths=[0.30, 0.70], bbox=[0, 0.02, 1, 0.98], cellLoc="left")
tb.auto_set_font_size(False); tb.set_fontsize(10)
for (r, c), cell in tb.get_celld().items():
    cell.set_edgecolor("0.75")
    if r == 0: cell.set_facecolor("#eeeeee"); cell.set_text_props(weight="bold")
fig.text(0.505, 0.54, "(c) Thông số đệm silicone đầu ngón", fontsize=12, va="bottom")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=C_PLA, ec=E_PLA, hatch="////", label="Tấm PLA"), Patch(fc=C_SIL, ec=E_SIL, label="Đệm silicone")],
          loc="upper center", bbox_to_anchor=(0.26, 0.33), ncol=2, frameon=False, fontsize=10.5)

fig.savefig("dem_silicone.png", dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.15)
print("Da luu dem_silicone.png")
