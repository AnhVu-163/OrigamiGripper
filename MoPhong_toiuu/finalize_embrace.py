"""Kiem chung + xuat ket qua ngon 2 dot om vat: python finalize_embrace.py <file.json> <ten>"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle
import core, embrace as em, evalgrip

DS = (20, 30, 40, 50, 60, 70, 80)


def trace(p, **kw):
    em.setp(p)
    return core.trace(p, ds=0.25, stop_gap=-300, s_max=75, **kw)


def rigid_rho(on):
    """Bat/tat che do ngon cung (khong co dot 2): rho = 0, khong co nep moi."""
    if on:
        em._rho_saved = em.rho_of
        em.rho_of = lambda P, phi: (np.zeros_like(phi), np.ones(len(phi), bool))
        core.MULT.update(AB=0, BX=0, BB=0)
    else:
        em.rho_of = em._rho_saved
        core.MULT.update(AB=4, BX=4, BB=2)


def summarize(p, T, ds=DS, **kw):
    out = {}
    for D in ds:
        r = em.embrace(p, D, T, **kw)
        out[D] = r
    return out


def row(r):
    if r.get("nc") == -1 and not r["ok"]:
        return "nhot long (2 dau ngon gap nhau truoc)"
    if not r["ok"]:
        return "KHONG (" + r["why"] + ")"
    tag = {1: "1 dot", 2: "2 dot"}.get(r["nc"], "dau ngon gap nhau")
    return "om %3.0f deg | %s | %s | F1 %.2f F2 %.2f | s %.1f | phi %.0f theta %.0f" % (
        r["wrap"], "MOC" if r["hook"] else "khong moc", tag, r["F1"], r["F2"], r["s_end"], r["phi"], r["th"])


def verify(p, T):
    st = em.state(p, T[:, 1], T[:, 2])
    P, th = st["P"], st["th"]
    X = em.Xpt(P, th)
    B0 = np.array([-(p["gx"] + 2 * p["a"]), p["gy"] + p["b"], 0.])
    A0 = np.array([-(p["gx"] + p["a"]), p["gy"] + 2 * p["b"], 0.])
    X0 = B0 + p["lx"] * np.array([-np.cos(p["gam"]), np.sin(p["gam"]), 0])
    tipx = em.chain(p, st["phi"], st["th"])[2][:, 0]
    n = int(np.argmax(tipx <= 0)) if (tipx <= 0).any() else len(T) - 1
    err = np.abs(np.linalg.norm(P["A"] - X, axis=1) - np.linalg.norm(A0 - X0))[:n + 1].max()   # chi vung lam viec
    hits, clr = set(), np.inf
    for i in range(0, n, max(1, n // 30)):
        V, Tr, lab = em.mesh(p, P, th, i)
        hits |= evalgrip.collisions(V, Tr, lab)
        clr = min(clr, evalgrip.clearance(V, Tr, lab)[0])
    print("Kiem chung: sai so |AX| %.1e mm; va cham %s; khe ho nho nhat %.1f mm; s khi 2 dau ngon gap %.1f mm"
          % (err, sorted(hits), clr, T[n, 0]))


def branches(p, T):
    """So nang luong nhanh cong vao va nhanh cong ra tai cung tu the."""
    st = em.state(p, T[:, 1], T[:, 2])
    P, phi = st["P"], st["phi"]
    a, b, gam = p["a"], p["b"], p["gam"]
    l = np.hypot(a, b); e = (P["A"] - P["B"]) / l
    ck = (-a * np.cos(gam) + b * np.sin(gam)) / l
    R = np.hypot(e[:, 0], e[:, 2])
    rhs = -(ck - e[:, 1] * np.sin(gam)) / np.cos(gam) / R
    rin = np.arctan2(e[:, 2], e[:, 0]) + np.arccos(np.clip(rhs, -1, 1)) - phi
    rout = np.arctan2(e[:, 2], e[:, 0]) - np.arccos(np.clip(rhs, -1, 1)) - phi
    print("Nhanh (s: rho vao / rho ra, deg):", [(round(float(T[i, 0])), round(float(np.degrees(rin[i]))), round(float(np.degrees(rout[i]))))
                                               for i in np.linspace(4, min(len(T) - 1, 160), 5).astype(int)])


def robustness(p):
    print("Do ben (moi dong: ket qua voi D = 40 / 55 / 70):")
    base = dict(p)
    cases = [("Danh nghia", base, None)]
    for nm, ks in [("Nep BB cung x2", dict(BB=2.)), ("Nep BB mem x0.5", dict(BB=.5)), ("Nep BX, AB cung x2", dict(BX=2., AB=2.)),
                   ("Ban le CC cung x2", dict(CC=2.)), ("Nep tam giac cung x2", dict(AC=2., AD=2., CD=2., DE=2., BC=2.))]:
        cases.append((nm, base, ks))
    for nm, q in [("H x0.8", {**base, "H": base["H"] * .8}), ("H x1.2", {**base, "H": base["H"] * 1.2}),
                  ("gam -2 deg", {**base, "gam": base["gam"] - np.radians(2)}), ("gam +2 deg", {**base, "gam": base["gam"] + np.radians(2)}),
                  ("a, b -0.3 mm", {**base, "a": base["a"] - .3, "b": base["b"] - .3}), ("a, b +0.3 mm", {**base, "a": base["a"] + .3, "b": base["b"] + .3})]:
        cases.append((nm, q, None))
    for nm, q, ks in cases:
        em.KS = ks
        T = trace(q, kscale=ks)
        r = [em.embrace(q, D, T) for D in (40, 55, 70)]
        print("  %-24s %s" % (nm, " / ".join("%3.0f%s%s" % (x["wrap"], "M" if x.get("hook") else "-", x.get("nc", "?")) if x["ok"]
                                             else ("long" if x.get("nc") == -1 else "x") for x in r)))
    em.KS = None


def mv_all(p, T):
    i = len(T) // 3
    st = em.state(p, T[i:i + 1, 1], T[i:i + 1, 2])
    F = em.folds2(st["P"], T[i:i + 1, 1], T[i:i + 1, 2], st["phi"])
    return {k: float(np.degrees(v[0])) for k, v in F.items()}


def mv_geo(p, T):
    """Mountain/valley nhin tu mat +z: tam 2 nghieng ve phia phap tuyen tam 1 -> valley."""
    i = len(T) // 3
    st = em.state(p, T[i:i + 1, 1], T[i:i + 1, 2])
    P = {k: st["P"][k][0] for k in "ABCDE"}
    phi, th, t1, psi = st["phi"][0], st["th"][0], T[i, 1], T[i, 2]
    X = em.Xpt(st["P"], st["th"])[0]
    mx, my = np.array([-1, 1, 1.]), np.array([1, -1, 1.])
    uD = np.array([-np.cos(th), 0, -np.sin(th)])
    Tip = P["B"] + p["lf"] * uD
    un = lambda v: v / np.linalg.norm(v)
    cen = lambda *v: np.mean(v, axis=0)
    A, B, C, D, E = (P[k] for k in "ABCDE")
    pan = dict(center=(np.zeros(3), np.array([0, 0, 1.])),
               trap=(cen(C, D, D * mx, C * mx), np.array([0, -np.sin(t1), np.cos(t1)])),
               strip=(cen(D, E, E * mx, D * mx), np.array([0, -np.sin(psi), np.cos(psi)])),
               ABC=(cen(A, B, C), un(np.cross(B - A, C - A))), ACD=(cen(A, C, D), un(np.cross(C - A, D - A))),
               ADE=(cen(A, D, E), un(np.cross(D - A, E - A))), K=(cen(A, B, X), un(np.cross(A - B, X - B))),
               prox=(cen(C, B, B * my, C * my), np.array([-np.sin(phi), 0, np.cos(phi)])),
               dist=(cen(B, B * my, Tip, Tip * my), np.array([-np.sin(th), 0, np.cos(th)])))
    cr = dict(CI=("center", "trap", C), DG=("trap", "strip", D), CC=("center", "prox", C), AC=("ABC", "ACD", (A + C) / 2),
              AD=("ACD", "ADE", (A + D) / 2), CD=("ACD", "trap", (C + D) / 2), DE=("ADE", "strip", (D + E) / 2),
              BC=("prox", "ABC", (B + C) / 2), AB=("ABC", "K", (A + B) / 2), BX=("K", "dist", (B + X) / 2), BB=("prox", "dist", B))
    return {k: ("V" if (pan[b][0] - pt) @ pan[a][1] > 0 else "M") for k, (a, b, pt) in cr.items()}


def write_svg(p, fn, MV):
    gx, gy, a, b = p["gx"], p["gy"], p["a"], p["b"]
    cx = gx + a
    f = dict(C=(-cx, gy), D=(-gx, gy + b), E=(-gx, gy + 3 * b), A=(-cx, gy + 2 * b), B=(-cx - a, gy + b))
    Bx, By = f["B"]
    f["X"] = (Bx - p["lx"] * np.cos(p["gam"]), By + p["lx"] * np.sin(p["gam"]))
    f["L"] = (Bx - p["lf"], p["wt"])
    col = dict(M="#ff0000", V="#0000ff", B="#000000")
    x0, y0, out = 105.0, 148.5, []

    def add(u, v, k, m=(1, 1), m2=(1, 1)):
        out.append(f'<path style="fill:none;stroke:{col[k]};stroke-width:0.2" d="M {x0 + u[0] * m[0]:.4f},{y0 - u[1] * m[1]:.4f} '
                   f'L {x0 + v[0] * m2[0]:.4f},{y0 - v[1] * m2[1]:.4f}"/>')
    for sx in (1, -1):
        for sy in (1, -1):
            m = (sx, sy)
            for u, v, k in (("A", "E", "B"), ("A", "X", "B"), ("X", "L", "B"), ("A", "C", MV["AC"]), ("A", "D", MV["AD"]),
                            ("C", "D", MV["CD"]), ("D", "E", MV["DE"]), ("B", "C", MV["BC"]), ("A", "B", MV["AB"]), ("B", "X", MV["BX"])):
                add(f[u], f[v], k, m, m)
    for sy in (1, -1):
        add(f["C"], f["C"], MV["CI"], (1, sy), (-1, sy)); add(f["D"], f["D"], MV["DG"], (1, sy), (-1, sy)); add(f["E"], f["E"], "B", (1, sy), (-1, sy))
    for sx in (1, -1):
        add(f["C"], f["C"], MV["CC"], (sx, 1), (sx, -1)); add(f["B"], f["B"], MV["BB"], (sx, 1), (sx, -1)); add(f["L"], f["L"], "B", (sx, 1), (sx, -1))
    open(fn, "w", encoding="utf-8").write('<?xml version="1.0" encoding="UTF-8"?>\n<svg width="210mm" height="297mm" viewBox="0 0 210 297" '
                                          'xmlns="http://www.w3.org/2000/svg">\n<!-- do: mountain, xanh: valley, den: bien -->\n' + "\n".join(out) + "\n</svg>\n")
    return f


def section(ax, p, phi, th, D, color="tab:orange", title=""):
    Hh, Bp, Tp = em.chain(p, np.array([phi]), np.array([th]))
    for sx in (1, -1):
        xs = np.array([Hh[0, 0], Bp[0, 0], Tp[0, 0]]) * sx
        ax.plot(xs, [0, Bp[0, 1], Tp[0, 1]], "-o", color=color, lw=3, ms=4, label="Ngón (đốt gốc, đốt ngoài)" if sx == 1 else None)
    ax.plot([-Hh[0, 0], Hh[0, 0]], [0, 0], "k", lw=3, label="Tấm giữa")
    if D:
        ax.add_patch(Circle((0, -(D / 2 + 1)), D / 2, color="0.8", zorder=0, label="Vật trụ"))
    ax.legend(loc="lower right", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-75, 75); ax.set_ylim(-95, 10); ax.grid(alpha=.3); ax.set_title(title, fontsize=12)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")


if __name__ == "__main__":
    src, tag = sys.argv[1], sys.argv[2]
    p = json.load(open(src))["p"]
    print("Tham so:", {k: round(np.degrees(v), 1) if k == "gam" else round(v, 2) for k, v in p.items()})
    T = trace(p)
    verify(p, T); branches(p, T)
    R = summarize(p, T)
    print("NGON 2 DOT:")
    for D, r in R.items():
        print("  D=%d: %s" % (D, row(r)))
    rigid_rho(True)
    Tr = trace(p)
    Rr = summarize(p, Tr)
    print("NGON CUNG cung chieu dai:")
    for D, r in Rr.items():
        print("  D=%d: %s" % (D, row(r)))
    rigid_rho(False)
    em.setp(p)
    robustness(p)
    F = mv_all(p, T); print("Goc gap co dau:", {k: round(v) for k, v in F.items()})

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(2, 3, 1)
    MVs = mv_geo(p, T)
    print("Mountain/Valley:", MVs)
    f = write_svg(p, f"{tag}.svg", MVs)
    import xml.etree.ElementTree as ET, re
    for e in ET.parse(f"{tag}.svg").getroot():
        d = re.findall(r"-?\d+\.\d+", e.get("d")); c = re.search(r"stroke:(#\w+)", e.get("style")).group(1)
        ax.plot([float(d[0]) - 105, float(d[2]) - 105], [148.5 - float(d[1]), 148.5 - float(d[3])], color=c, lw=1.2)
    for n, q in f.items():
        ax.annotate(n, q, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) Mẫu nếp gấp (đỏ: núi, xanh: thung lũng)")
    for k, D in enumerate((40, 55, 70)):
        r = R.get(D) or em.embrace(p, D, T)
        if D not in R:
            r = em.embrace(p, D, T)
        a2 = fig.add_subplot(2, 3, 2 + k if k < 2 else 4)
        if r["ok"]:
            section(a2, p, np.radians(r["phi"]), np.radians(r["th"]), D, title="(%s) D = %d mm, T = 2 k/mm: góc ôm %.0f°%s" % ("bcd"[k], D, r["wrap"], ", bao giữ" if r["hook"] else ""))
    ax = fig.add_subplot(2, 3, 5)
    ds = list(R)
    ax.plot(ds, [R[d]["wrap"] if R[d]["ok"] else np.nan for d in ds], "o-", color="tab:orange", label="Ngón hai đốt")
    ax.plot(ds, [Rr[d]["wrap"] if Rr[d]["ok"] else np.nan for d in ds], "s--", color="0.5", label="Ngón cứng một đốt")
    ax.axhline(180, color="r", lw=.8); ax.set_xlabel("Đường kính vật D (mm)"); ax.set_ylabel("Góc ôm (°)")
    ax.grid(alpha=.3); ax.legend(); ax.set_title("(e) Góc ôm theo D (đường đỏ: 180°)")
    a3 = fig.add_subplot(2, 3, 6, projection="3d")
    st = em.state(p, T[:, 1], T[:, 2]); r55 = em.embrace(p, 55, T)
    if r55["ok"]:
        q = r55["q"]; s1 = em.state(p, q[:1], q[1:])
        V, Tt, lab = em.mesh(p, s1["P"], s1["th"], 0)
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        cm = dict(p="#fdae6b", d="#e6550d", K="#a1d99b")
        a3.add_collection3d(Poly3DCollection(V[Tt], facecolors=[cm.get(l[0], "#9ecae1") for l in lab], edgecolors="k", linewidths=.2, alpha=.9))
        a3.set_xlim(-70, 70); a3.set_ylim(-45, 45); a3.set_zlim(-75, 35); a3.set_box_aspect((1.4, .9, 1.1)); a3.view_init(12, -70); a3.set_axis_off()
        a3.set_title("(f) Tư thế 3D khi ôm D = 55 mm")
    fig.tight_layout(); fig.savefig(f"{tag}_overview.png", dpi=130)

    r = em.embrace(p, 55, T)
    fr = [(np.degrees(0), 0)]
    st = em.state(p, T[:, 1], T[:, 2])
    s_c = r["s1"]; seq = [(st["phi"][i], st["th"][i]) for i in range(0, int(np.argmin(abs(T[:, 0] - s_c))), 3)]
    seq += [(a, b) for (_, _, _, a, b) in r["path"][::2]]
    f2, a2 = plt.subplots(figsize=(6, 4.2))
    def upd(n):
        a2.cla(); section(a2, p, seq[n][0], seq[n][1], 55, title="Om vat D = 55 mm (mat cat xOz)")
    animation.FuncAnimation(f2, upd, frames=len(seq)).save(f"{tag}.gif", writer="pillow", fps=12)
    print("Da luu", tag)
