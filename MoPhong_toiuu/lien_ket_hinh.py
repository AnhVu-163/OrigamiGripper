"""Ghep anh render Blender + chu thich: python lien_ket_hinh.py -> LienKet/lien_ket.png"""
import sys, json, matplotlib
sys.stdout.reconfigure(encoding="utf-8")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

L = json.load(open("LienKet/nhan.json"))
A = mpimg.imread("LienKet/lap_rap_cat.png"); B = mpimg.imread("LienKet/chi_tiet.png")
fig = plt.figure(figsize=(17, 21))
a1 = fig.add_axes([0, .47, 1, .5]); a2 = fig.add_axes([0, 0, 1, .46])
LN = dict(arrowstyle="-", color="#444444", lw=.8)
KW = dict(fontsize=13, va="center", bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#bbbbbb", lw=.6))
a1.imshow(A); a1.axis("off")
cat = {"04": ("④ Nắp + mặt bích tay máy", -1), "03": ("③ Vỏ hộp", -1), "vach": ("Vách đỡ servo (phía sau)", -1),
       "05": ("⑤ Tang cuốn 2 rãnh, R = 10", -1), "cuon2": ("Nhánh −y vào đáy tang (rãnh thứ 2)", -1),
       "01": ("① Kẹp trên: khối bắt vỏ", -1), "rib": ("① Kẹp trên: gân 5,5 mm", -1), "02": ("② Kẹp dưới + lưỡi chặn CI 5°", -1),
       "servo": ("Servo MG996R (phía sau tang)", 1), "cuon": ("Nhánh +y cuốn lên đỉnh tang", 1), "bi": ("Con lăn: ổ bi 603ZZ, trục M3", 1),
       "san": ("Cửa sổ cáp trên đáy vỏ", 1), "cap": ("Cáp PE bện Ø0,5", 1), "E": ("Buộc cáp giữa cạnh E–E′", 1)}
Wd = A.shape[1]
for side in (-1, 1):
    ks = sorted([k for k in cat if cat[k][1] == side], key=lambda k: L["cat"][k][1])
    yl = -1e9
    for k in ks:
        x, y = L["cat"][k]; ty = max(y, yl + 52); yl = ty
        tx = 40 if side < 0 else Wd - 40
        a1.annotate(cat[k][0], (x, y), xytext=(tx, ty), arrowprops=LN, ha="left" if side < 0 else "right", **KW)
        a1.plot(x, y, "o", ms=4, color="#222222")
a1.text(30, 40, "Mặt cắt lắp ráp tại mặt phẳng cáp, nhìn dọc trục x (tư thế ôm vật D = 60, vật ẩn)", fontsize=17, weight="bold")
a2.imshow(B); a2.axis("off")
ct = {"01": ("① Kẹp trên + gân: in úp, mặt khối gân xuống bàn", (60, -90)), "02": ("② Kẹp dưới: in phẳng, mặt lưỡi chặn lên trên", (60, 90)),
      "03": ("③ Vỏ hộp: in đáy xuống bàn", (-60, 170)), "04": ("④ Nắp: in mặt trên xuống bàn", (60, -60)), "05": ("⑤ Tang: in mặt horn xuống bàn", (-60, 130))}
for k, (t, (dx, dy)) in ct.items():
    x, y = L["ct"][k]
    a2.annotate(t, (x, y), xytext=(x + dx, y + dy), arrowprops=LN, ha="left" if dx > 0 else "right", **KW)
    a2.plot(x, y, "o", ms=4, color="#222222")
a2.text(30, 40, "5 chi tiết in 3D (file STL trong thư mục LienKet)", fontsize=17, weight="bold")
fig.savefig("LienKet/lien_ket.png", dpi=80, facecolor="white")
print("Da luu LienKet/lien_ket.png")
