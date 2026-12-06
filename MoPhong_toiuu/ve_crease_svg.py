"""Xuat crease pattern (mau gap phang) ra SVG de chinh/ghi chu trong Inkscape.
Dung: python ve_crease_svg.py [file.json] [ra.svg]      mac dinh: che_tao.json om_2dot_crease.svg
Quy uoc mau (dung voi MoPhong_SVG/mo_phong_svg.py): #ff0000 = M (nui), #0000ff = V (thung lung), #000000 = B (cat).
Don vi mm, goc O o tam trang; nhin tu phia cap (+z). Layer "Nhan" chi co chu (mo_phong_svg bo qua chu).
"""
import sys, json
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
fn = sys.argv[1] if len(sys.argv) > 1 else "che_tao.json"
out = sys.argv[2] if len(sys.argv) > 2 else "om_2dot_crease.svg"
p = json.load(open(fn, encoding="utf-8"))["p"]
gx, gy, a, b, lf, wt, gam, lx = (p[k] for k in ("gx", "gy", "a", "b", "lf", "wt", "gam", "lx"))
cx = gx + a
f = dict(C=(-cx, gy), D=(-gx, gy + b), E=(-gx, gy + 3 * b), A=(-cx, gy + 2 * b), B=(-cx - a, gy + b))
f["X"] = (f["B"][0] - lx * np.cos(gam), f["B"][1] + lx * np.sin(gam))
f["L"] = (f["B"][0] - lf, wt)
f = {k: np.array(v) for k, v in f.items()}

MV = dict(CI="V", DG="M", CC="M", AC="M", AD="V", CD="M", DE="M", BC="M", AB="V", BX="M", BB="M")
COL = dict(M="#ff0000", V="#0000ff", B="#000000")

# (diem dau, diem cuoi, loai, ten) trong goc phan tu x<0, y>0; doi xung ra 4 goc
quarter = [("A", "E", "B", "A–E"), ("A", "X", "B", "A–X"), ("X", "L", "B", "X–L"),
           ("A", "C", MV["AC"], "AC"), ("A", "D", MV["AD"], "AD"), ("C", "D", MV["CD"], "CD"),
           ("D", "E", MV["DE"], "DE"), ("B", "C", MV["BC"], "BC"), ("A", "B", MV["AB"], "AB"), ("B", "X", MV["BX"], "BX")]
seg = []                                   # (p, q, loai, ten, ve_nhan)
for sx in (1, -1):
    for sy in (1, -1):
        m = np.array([sx, sy])
        for u, v, k, ten in quarter:
            seg.append((f[u] * m, f[v] * m, k, ten, sx == 1 and sy == 1))
# nep/canh cat di qua truc x hoac truc y
for sy in (1, -1):
    for n, k, ten in (("C", MV["CI"], "CI"), ("D", MV["DG"], "DG"), ("E", "B", "E–E'")):
        seg.append((np.array([f[n][0], f[n][1] * sy]), np.array([-f[n][0], f[n][1] * sy]), k, ten, sy == 1))
for sx in (1, -1):
    for n, k, ten in (("C", MV["CC"], "CC'"), ("B", MV["BB"], "BB'"), ("L", "B", "L–L'")):
        seg.append((np.array([f[n][0] * sx, f[n][1]]), np.array([f[n][0] * sx, -f[n][1]]), k, ten, sx == 1))

# trang: le 12 mm quanh hinh
P = np.array([q for s_ in seg for q in s_[:2]])
W = 2 * np.abs(P[:, 0]).max() + 24
H = 2 * np.abs(P[:, 1]).max() + 30
ox, oy = W / 2, H / 2 + 3
T = lambda q: (ox + q[0], oy - q[1])     # y SVG huong xuong

L = []
L.append('<?xml version="1.0" encoding="UTF-8"?>')
L.append(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
         f'width="{W:.1f}mm" height="{H:.1f}mm" viewBox="0 0 {W:.1f} {H:.1f}">')
L.append(f'<!-- Crease pattern {fn}: do = nui (M), xanh = thung lung (V), den = duong cat (B). Don vi mm, O = ({ox:.1f}, {oy:.1f}) -->')
L.append('<g inkscape:groupmode="layer" inkscape:label="Nep gap" id="nep">')
for i, (q, r, k, ten, _) in enumerate(seg):
    (x1, y1), (x2, y2) = T(q), T(r)
    L.append(f'  <path id="s{i}_{ten.replace(chr(39), "p").replace("–", "")}" style="fill:none;stroke:{COL[k]};stroke-width:0.4;stroke-linecap:round" '
             f'd="M {x1:.4f},{y1:.4f} L {x2:.4f},{y2:.4f}"/>')
L.append('</g>')

L.append('<g inkscape:groupmode="layer" inkscape:label="Nhan" id="nhan" style="font-family:Arial,sans-serif">')
off = dict(A=(0.8, -1.5), B=(-3.2, -1.2), C=(-3.4, 3.6), D=(1.2, 3.6), E=(-3.0, -1.4), X=(-1.5, -1.8), L=(-4.0, 0.8))
for n, q in f.items():
    for sx in (1, -1):
        for sy in (1, -1):
            x, y = T(q * (sx, sy))
            x0, y0 = off[n]
            nm = n + ("'" if sy < 0 else "") + ("₁" if sx < 0 else "")
            L.append(f'  <circle cx="{x:.3f}" cy="{y:.3f}" r="0.6" style="fill:#000000"/>')
            L.append(f'  <text x="{x + x0 * sx:.3f}" y="{y + (y0 if sy > 0 else -y0 + 2.4):.3f}" '
                     f'style="font-size:3.4px;font-weight:bold;fill:#000000;text-anchor:middle">{nm}</text>')
L.append(f'  <text x="{ox:.3f}" y="{oy + 1.3:.3f}" style="font-size:2.8px;fill:#555555;text-anchor:middle">O</text>')
for q, r, k, ten, ve in seg:
    if not ve or k == "B":
        continue
    m = (q + r) / 2
    x, y = T(m)
    L.append(f'  <text x="{x:.3f}" y="{y - 0.8:.3f}" style="font-size:2.6px;fill:{COL[k]};text-anchor:middle">{ten}</text>')
L.append(f'  <text x="4" y="{H - 4:.1f}" style="font-size:3.2px;fill:#333333">'
         f'Đỏ: nếp núi (M) — Xanh: nếp thung lũng (V) — Đen: đường cắt. Tấm {2 * abs(f["L"][0]):.1f} × {2 * f["E"][1]:.1f} mm, nhìn từ phía cáp.</text>')
L.append('</g>')
L.append('</svg>')
open(out, "w", encoding="utf-8").write("\n".join(L))
print("Da luu", out, f"({W:.1f} x {H:.1f} mm, {len(seg)} doan)")
