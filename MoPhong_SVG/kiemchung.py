"""Kiem chung mo_phong_svg.py voi mo hinh core.py: xuat embrace_gon.json ra SVG, mo phong, so goc phi theo do rut cap."""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "../MoPhong_toiuu")
import os; os.chdir("../MoPhong_toiuu")
import core, embrace as em, finalize_embrace as fe
p = json.load(open("embrace_gon.json"))["p"]; em.setp(p)
os.chdir("../MoPhong_SVG")
gx, gy, a, b, lf, wt, gam, lx = (p[k] for k in ("gx", "gy", "a", "b", "lf", "wt", "gam", "lx"))
cx = gx + a
Q = dict(C=(-cx, gy), D=(-gx, gy + b), E=(-gx, gy + 3 * b), A=(-cx, gy + 2 * b), B=(-cx - a, gy + b))
Q["X"] = (Q["B"][0] - lx * np.cos(gam), Q["B"][1] + lx * np.sin(gam))
Q["L"] = (Q["B"][0] - lf, wt)
MV = dict(CI="V", DG="M", CC="M", AC="M", AD="V", CD="M", DE="M", BC="M", AB="V", BX="M", BB="M")
COL = dict(M="#ff0000", V="#0000ff", B="#000000")
lines = []
def P(n, sx, sy): x, y = Q[n]; return (sx * x, sy * y)
def add(p1, p2, k): lines.append((p1, p2, COL[k]))
for sx in (1, -1):
    for sy in (1, -1):
        add(P("C", sx, sy), P("A", sx, sy), MV["AC"]); add(P("A", sx, sy), P("D", sx, sy), MV["AD"])
        add(P("C", sx, sy), P("D", sx, sy), MV["CD"]); add(P("D", sx, sy), P("E", sx, sy), MV["DE"])
        add(P("C", sx, sy), P("B", sx, sy), MV["BC"]); add(P("A", sx, sy), P("B", sx, sy), MV["AB"])
        add(P("B", sx, sy), P("X", sx, sy), MV["BX"])
        add(P("A", sx, sy), P("E", sx, sy), "B"); add(P("A", sx, sy), P("X", sx, sy), "B"); add(P("X", sx, sy), P("L", sx, sy), "B")
    add(P("C", sx, 1), P("C", sx, -1), MV["CC"]); add(P("B", sx, 1), P("B", sx, -1), MV["BB"])
    add(P("L", sx, 1), P("L", sx, -1), "B")
for sy in (1, -1):
    add(P("C", 1, sy), P("C", -1, sy), MV["CI"]); add(P("D", 1, sy), P("D", -1, sy), MV["DG"]); add(P("E", 1, sy), P("E", -1, sy), "B")
with open("kiemchung_gon.svg", "w") as f:
    f.write('<svg xmlns="http://www.w3.org/2000/svg" width="200mm" height="200mm" viewBox="-100 -100 200 200">\n')
    for (x1, y1), (x2, y2), c in lines:
        f.write(f'<path style="stroke:{c};stroke-width:0.2" d="M {x1:.4f},{-y1:.4f} L {x2:.4f},{-y2:.4f}"/>\n')
    f.write("</svg>\n")
import mo_phong_svg as ms
pat = ms.Pattern(ms.read_svg("kiemchung_gon.svg"), ms.MAC_DINH, 0.05)
model = ms.Model(pat)
print("tam", len(pat.F), "nep", len(pat.creases))
hist, anchors, guides, _ = ms.simulate(model, p["H"], p["yg"], 1.0, 60, verbose=False)
T = fe.trace(p); st = em.state(p, T[:, 1], T[:, 2])
# phi: goc nep CC trong mo hinh SVG
V = pat.V
cc = [e for e, fs in pat.creases if abs(V[e[0]][0] - V[e[1]][0]) < 1e-6 and abs(abs(V[e[0]][0]) - cx) < 1e-3 and abs(V[e[0]][1] + V[e[1]][1]) < 1e-3]
ci = [e for e, fs in pat.creases if abs(V[e[0]][1] - V[e[1]][1]) < 1e-6 and abs(abs(V[e[0]][1]) - gy) < 1e-3]
print("s(mm) | core: t1 phi | svg: t1 phi | khe")
for h in hist[::5] + [hist[-1]]:
    A = model.fold_angles(model.frames(h["th"]))
    i = int(np.argmin(abs(T[:, 0] - h["s"])))
    print(f"{h['s']:5.1f} | {np.degrees(T[i,1]):5.1f} {np.degrees(st['phi'][i]):6.1f} | {np.degrees(A[ci[0]]):6.1f} {np.degrees(A[cc[0]]):6.1f} | {h['gap']:5.1f}")
