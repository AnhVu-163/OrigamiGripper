"""GIF crease pattern gap 3D: python fold_gif.py <file.json> <ten_gif>"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import core, embrace as em
import finalize_embrace as fe

COL = dict(M="#e41a1c", V="#1f4fd8", B="#222222")
FACE = dict(center="#9ecae1", trap="#c6dbef", strip="#deebf7", ABC="#bcbddc", ACD="#dadaeb", ADE="#efedf5",
            K="#a1d99b", prox="#fdae6b", dist="#e6550d")


def nodes(p, st, i):
    q = {k: st["P"][k][i] for k in "ABCDE"}
    th = st["th"][i]
    uD = np.array([-np.cos(th), 0, -np.sin(th)])
    q["X"] = em.Xpt({"B": st["P"]["B"][i:i + 1]}, np.array([th]))[0]
    q["L"] = q["B"] + p["lf"] * uD + np.array([0, p["wt"] - q["B"][1], 0])
    return q


def geometry(q, MV):
    N = lambda n, sx=1, sy=1: q[n] * np.array([sx, sy, 1])
    polys, cols, lines, lc = [], [], [], []

    def poly(pts, name):
        polys.append(np.array(pts)); cols.append(FACE[name])

    def line(a, b, kind):
        lines.append((a, b)); lc.append(COL[kind])
    poly([N("C"), N("C", -1), N("C", -1, -1), N("C", 1, -1)], "center")
    for sy in (1, -1):
        poly([N("C", 1, sy), N("D", 1, sy), N("D", -1, sy), N("C", -1, sy)], "trap")
        poly([N("D", 1, sy), N("E", 1, sy), N("E", -1, sy), N("D", -1, sy)], "strip")
        line(N("C", 1, sy), N("C", -1, sy), MV["CI"]); line(N("D", 1, sy), N("D", -1, sy), MV["DG"])
        line(N("E", 1, sy), N("E", -1, sy), "B")
        for sx in (1, -1):
            for nm, tri in (("ABC", "ABC"), ("ACD", "ACD"), ("ADE", "ADE"), ("K", "BAX")):
                poly([N(c, sx, sy) for c in tri], nm)
            for u, v, k in (("A", "E", "B"), ("A", "X", "B"), ("X", "L", "B"), ("A", "C", MV["AC"]), ("A", "D", MV["AD"]),
                            ("C", "D", MV["CD"]), ("D", "E", MV["DE"]), ("B", "C", MV["BC"]), ("A", "B", MV["AB"]), ("B", "X", MV["BX"])):
                line(N(u, sx, sy), N(v, sx, sy), k)
    for sx in (1, -1):
        poly([N("C", sx, 1), N("B", sx, 1), N("B", sx, -1), N("C", sx, -1)], "prox")
        poly([N("B", sx, 1), N("X", sx, 1), N("L", sx, 1), N("L", sx, -1), N("X", sx, -1), N("B", sx, -1)], "dist")
        line(N("C", sx, 1), N("C", sx, -1), MV["CC"]); line(N("B", sx, 1), N("B", sx, -1), MV["BB"])
        line(N("L", sx, 1), N("L", sx, -1), "B")
    return polys, cols, lines, lc


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    p = json.load(open(src))["p"]
    T = fe.trace(p)
    st = em.state(p, T[:, 1], T[:, 2])
    tipx = em.chain(p, st["phi"], st["th"])[2][:, 0]
    n = int(np.argmax(tipx <= 2.0))                       # dung khi 2 dau ngon gan gap nhau
    MV = fe.mv_geo(p, T)
    idx = np.linspace(0, n, 42).astype(int)
    seq = [0] * 6 + list(idx) + [idx[-1]] * 8 + list(idx[::-1])

    fig = plt.figure(figsize=(11, 5.2))
    ax0 = fig.add_axes([0.01, 0.05, 0.42, 0.85])
    ax = fig.add_axes([0.42, 0.0, 0.58, 1.0], projection="3d")
    flat = np.zeros(1)
    # mau phang: lay tu trang thai dau, ep z = 0 theo toa do phang
    gx, gy, a, b = p["gx"], p["gy"], p["a"], p["b"]; cx = gx + a
    Bf = np.array([-cx - a, gy + b, 0.])
    qf = dict(C=np.array([-cx, gy, 0.]), D=np.array([-gx, gy + b, 0.]), E=np.array([-gx, gy + 3 * b, 0.]),
              A=np.array([-cx, gy + 2 * b, 0.]), B=Bf,
              X=Bf + p["lx"] * np.array([-np.cos(p["gam"]), np.sin(p["gam"]), 0]),
              L=np.array([Bf[0] - p["lf"], p["wt"], 0.]))
    _, _, ln, lc = geometry(qf, MV)
    for (u, v), c in zip(ln, lc):
        ax0.plot([u[0], v[0]], [u[1], v[1]], color=c, lw=1.4)
    ax0.plot([], [], color=COL["M"], label="Mountain"); ax0.plot([], [], color=COL["V"], label="Valley")
    ax0.plot([], [], color=COL["B"], label="Bien tam")
    ax0.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.08))
    ax0.set_aspect("equal"); ax0.axis("off"); ax0.set_title("Crease pattern")

    info = fig.text(0.71, 0.9, "", ha="center", fontsize=11)

    def upd(k):
        i = seq[k]
        ax.cla()
        polys, cols, lines, lc = geometry(nodes(p, st, i), MV)
        ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="none", alpha=.92))
        ax.add_collection3d(Line3DCollection(lines, colors=lc, linewidths=1.1))
        ax.set_xlim(-80, 80); ax.set_ylim(-50, 50); ax.set_zlim(-65, 40)
        ax.set_box_aspect((1.6, 1.0, 1.05)); ax.view_init(elev=16, azim=-62); ax.set_axis_off()
        info.set_text("Rut cap %.0f mm | dot goc %.0f deg | dot ngoai cong them %.0f deg"
                      % (T[i, 0], np.degrees(st["phi"][i]), np.degrees(st["th"][i] - st["phi"][i])))
    animation.FuncAnimation(fig, upd, frames=len(seq)).save(out, writer="pillow", fps=12, dpi=90)
    for name, i in (("mid", idx[len(idx) // 2]), ("end", idx[-1])):
        upd(seq.index(i)); fig.savefig(out.replace(".gif", f"_{name}.png"), dpi=90)
    print("Da luu", out, "so khung", len(seq), "s cuoi %.1f" % T[n, 0])
