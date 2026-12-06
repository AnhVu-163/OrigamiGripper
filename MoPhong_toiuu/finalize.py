"""Kiem chung, ve va xuat SVG cho 1 thiet ke: python finalize.py <ten_file_best> <ten_ket_qua>"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import core, grip, evalgrip, opt

Q_EDGES = ["AB", "AC", "AD", "AE", "BC", "CD", "DE", "BL"]      # 1/4 mo hinh


def segs(P, i=None):
    q = {k: (P[k] if i is None else P[k][i]) for k in "ABCDEL"}
    out = []
    for sx in (1, -1):
        for sy in (1, -1):
            m = np.array([sx, sy, 1.0])
            out += [(q[e[0]] * m, q[e[1]] * m) for e in Q_EDGES]
            out += [(q["C"] * m, q["C"] * m * [1, -1, 1]), (q["C"] * m, q["C"] * m * [-1, 1, 1]),
                    (q["D"] * m, q["D"] * m * [-1, 1, 1]), (q["E"] * m, q["E"] * m * [-1, 1, 1]),
                    (q["L"] * m, q["L"] * m * [1, -1, 1])]
    return out


def verify(p, T):
    """Kiem tra doc lap tren toan quy dao + doan kep."""
    s, t1, psi, phi, gap, _ = T.T
    P, _, _ = core.pose(p, t1, psi)
    F0 = core.flat(p)
    err = max(np.abs(np.linalg.norm(P[e[0]] - P[e[1]], axis=1) - np.linalg.norm(F0[e[0]] - F0[e[1]])).max() for e in Q_EDGES)
    hits, clr = set(), np.inf
    for i in range(0, len(s), max(1, len(s) // 40)):
        V, Tr, lab = evalgrip.mesh(p, P, i)
        hits |= evalgrip.collisions(V, Tr, lab)
        if gap[i] > 3:
            clr = min(clr, evalgrip.clearance(V, Tr, lab)[0])
    ghits, gfold, gclr = set(), 0, np.inf
    for w in opt.WS:
        c = grip.grip_curve(p, w, T, Tmax=opt.TREF * 1.05, dq=np.radians(1.0), nmax=150)
        c = c[c[:, 0] <= opt.TREF * 1.02]
        Pg, ph, _ = core.pose(p, c[:, 3], c[:, 4])
        Fd = core.folds(Pg, c[:, 3], c[:, 4], ph)
        gfold = max(gfold, max(np.degrees(np.abs(v)).max() for v in Fd.values()))
        for i in range(0, len(c), max(1, len(c) // 8)):
            V, Tr, lab = evalgrip.mesh(p, Pg, i)
            ghits |= evalgrip.collisions(V, Tr, lab)
            gclr = min(gclr, evalgrip.clearance(V, Tr, lab)[0])
    return dict(len_err=err, hits=sorted(hits), clearance=clr, grip_hits=sorted(ghits), grip_fold=gfold, grip_clearance=gclr)


def force(p, w, kscale=None):
    T = core.trace(p, ds=0.5, kscale=kscale)
    if not len(T) or T[-1, 4] > 0.5:
        return None
    c = grip.grip_curve(p, w, T, kscale=kscale, Tmax=opt.TREF * 1.05, dq=np.radians(1.0), nmax=200)
    if len(c) < 3 or c[-1, 0] < opt.TREF:
        return None
    return float(np.interp(opt.TREF, c[:, 0], c[:, 1])), float(T[-1, 0]), float(c[0, 0])


def robustness(p):
    print("Do ben (F tai w = 30 mm | rut cap de khep | T0):")
    cases = [("Danh nghia", p, None)]
    for nm, ks in [("Nep DG mem x0.5", dict(DG=.5)), ("Nep DG cung x2", dict(DG=2.)), ("Ban le CC cung x2", dict(CC=2.)),
                   ("Ban le CC mem x0.5", dict(CC=.5)), ("Nep CI cung x2", dict(CI=2.)),
                   ("Nep tam giac cung x2", dict(AC=2., AD=2., CD=2., DE=2., BC=2.))]:
        cases.append((nm, p, ks))
    for f in (0.8, 1.2):
        cases.append((f"Diem dan cap H x{f}", {**p, "H": p["H"] * f}, None))
    for d in (-0.3, 0.3):
        cases.append((f"Sai so in {d:+.1f} mm (a, b)", {**p, "a": p["a"] + d, "b": p["b"] + d}, None))
    for nm, q, ks in cases:
        r = force(q, 30, ks)
        print("  %-28s %s" % (nm, "KHONG KHEP/KEP DUOC" if r is None else "F %.2f | s %.1f mm | T0 %.2f" % r))


def mv(p, T):
    """Mountain/valley nhin tu mat +z, xet o giua hanh trinh."""
    i = len(T) // 2
    s, t1, psi, phi, gap, _ = T[i]
    P, _, _ = core.pose(p, np.array([t1]), np.array([psi]))
    q = {k: P[k][0] for k in "ABCDE"}
    q["L"] = P["L"][0]
    mx = np.array([-1, 1, 1.0]); my = np.array([1, -1, 1.0])
    cen = lambda *v: np.mean(v, axis=0)
    nrm = lambda a, b, c: (lambda n: n / np.linalg.norm(n))(np.cross(b - a, c - a))
    pan = dict(center=(cen(q["C"], q["C"] * mx, q["C"] * my, q["C"] * mx * my), np.array([0, 0, 1.0])),
               trap=(cen(q["C"], q["D"], q["D"] * mx, q["C"] * mx), nrm(q["C"], q["C"] * mx, q["D"])),
               strip=(cen(q["D"], q["E"], q["E"] * mx, q["D"] * mx), nrm(q["D"], q["D"] * mx, q["E"])),
               ABC=(cen(q["A"], q["B"], q["C"]), nrm(q["A"], q["B"], q["C"])),
               ACD=(cen(q["A"], q["C"], q["D"]), nrm(q["A"], q["C"], q["D"])),
               ADE=(cen(q["A"], q["D"], q["E"]), nrm(q["A"], q["D"], q["E"])),
               finger=(cen(q["C"], q["B"], q["L"], q["C"] * my), None))
    pan["finger"] = (pan["finger"][0], np.array([-np.sin(phi), 0, np.cos(phi)]))
    cr = dict(CI=("center", "trap", q["C"]), DG=("trap", "strip", q["D"]), CC=("center", "finger", q["C"]),
              AC=("ABC", "ACD", (q["A"] + q["C"]) / 2), AD=("ACD", "ADE", (q["A"] + q["D"]) / 2),
              CD=("ACD", "trap", (q["C"] + q["D"]) / 2), DE=("ADE", "strip", (q["D"] + q["E"]) / 2),
              BC=("finger", "ABC", (q["B"] + q["C"]) / 2))
    out = {}
    for k, (a, b, pt) in cr.items():
        # dung tam 2 de xem nghieng ve phia phap tuyen cua tam 1 hay nguoc lai
        d = (pan[b][0] - pt) @ pan[a][1]
        out[k] = "V" if d > 0 else "M"
    return out


def write_svg(p, MV, fn):
    F = core.flat(p)
    cx0, cy0 = 105.0, 148.5
    col = dict(M="#ff0000", V="#0000ff", B="#000000")
    L = []
    def add(a, b, kind):
        L.append(f'<path style="fill:none;stroke:{col[kind]};stroke-width:0.2" '
                 f'd="M {cx0 + a[0]:.4f},{cy0 - a[1]:.4f} L {cx0 + b[0]:.4f},{cy0 - b[1]:.4f}"/>')
    for sx in (1, -1):
        for sy in (1, -1):
            m = np.array([sx, sy, 1.0]); f = {k: v * m for k, v in F.items()}
            add(f["A"], f["B"], "B"); add(f["A"], f["E"], "B"); add(f["B"], f["L"], "B")
            add(f["A"], f["C"], MV["AC"]); add(f["A"], f["D"], MV["AD"]); add(f["C"], f["D"], MV["CD"])
            add(f["D"], f["E"], MV["DE"]); add(f["B"], f["C"], MV["BC"])
    for sy in (1, -1):
        m = np.array([1, sy, 1.0])
        add(F["C"] * m, F["C"] * m * [-1, 1, 1], MV["CI"]); add(F["D"] * m, F["D"] * m * [-1, 1, 1], MV["DG"])
        add(F["E"] * m, F["E"] * m * [-1, 1, 1], "B")
    for sx in (1, -1):
        m = np.array([sx, 1, 1.0])
        add(F["C"] * m, F["C"] * m * [1, -1, 1], MV["CC"]); add(F["L"] * m, F["L"] * m * [1, -1, 1], "B")
    open(fn, "w", encoding="utf-8").write(
        '<?xml version="1.0" encoding="UTF-8"?>\n<svg width="210mm" height="297mm" viewBox="0 0 210 297" '
        'xmlns="http://www.w3.org/2000/svg">\n<!-- do: mountain, xanh: valley, den: bien (nhin tu mat tren) -->\n'
        + "\n".join(L) + "\n</svg>\n")


def d3(ax, p, P, i, color, title):
    for a, b in segs(core.flat(p)):
        ax.plot(*zip(a, b), color="0.65", ls="--", lw=.8)
    for a, b in segs(P, i):
        ax.plot(*zip(a, b), color=color, lw=2.2)
    ax.scatter(0, 0, 0, color="k", s=12); ax.set_title(title)
    ax.set_box_aspect((2, 1.2, 1.4)); ax.set_axis_off()
    ax.set_xlim(-80, 80); ax.set_ylim(-48, 48); ax.set_zlim(-70, 40); ax.view_init(elev=22, azim=-55)


def d2(ax, P, i, u, v, names, title, xl, yl):
    for a, b in segs(P, i):
        ax.plot([a[u], b[u]], [a[v], b[v]], color="tab:orange", lw=2)
    for n in names:
        ax.annotate(n, (P[n][i, u], P[n][i, v]), xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="0.6", ls="--"); ax.set_aspect("equal")
    ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)


if __name__ == "__main__":
    src, tag = sys.argv[1], sys.argv[2]
    p = json.load(open(src))["p"] if src != "base" else core.BASE
    print("Tham so:", {k: round(v, 2) for k, v in p.items()})
    T = core.trace(p)
    B = core.trace(core.BASE)
    print("Kiem chung:", verify(p, T))
    robustness(p)
    MV = mv(p, T); print("Mountain/Valley:", MV)
    write_svg(p, MV, f"{tag}.svg")

    s, t1, psi, phi, gap, _ = T.T
    P, _, _ = core.pose(p, t1, psi)
    Fp = core.flat(p)
    mid = int(np.argmin(np.abs(gap - 40)))
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(2, 3, 1)
    for a, b in segs(Fp):
        ax.plot([a[0], b[0]], [a[1], b[1]], "k", lw=1.5)
    for n in "ABCDEL":
        ax.annotate(n, Fp[n][:2], xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) Crease pattern toi uu")
    d2(fig.add_subplot(2, 3, 2), P, mid, 0, 2, "ACDEL", "(b) Khe 40 mm - mat xOz", "x (mm)", "z (mm)")
    d2(fig.add_subplot(2, 3, 3), P, mid, 1, 2, "ABCDE", "(c) Khe 40 mm - mat yOz", "y (mm)", "z (mm)")
    d3(fig.add_subplot(2, 3, 4, projection="3d"), p, P, mid, "tab:orange", "(d) Dang kep (khe 40 mm)")
    d3(fig.add_subplot(2, 3, 5, projection="3d"), p, P, len(s) - 1, "tab:blue", "(e) Khep kin (khe 0)")
    ax = fig.add_subplot(2, 3, 6)
    ax.plot(B[:, 0], B[0, 4] - B[:, 4], color="0.6", ls="--", label="new design (goc)")
    ax.plot(s, gap[0] - gap, color="tab:orange", lw=2, label="Toi uu")
    ax.set_xlabel("Input - do rut cap (mm)"); ax.set_ylabel("Output - do co khe dau ngon (mm)")
    ax.grid(alpha=.3); ax.legend(); ax.set_title("Quan he vao/ra")
    fig.tight_layout(); fig.savefig(f"{tag}_overview.png", dpi=130)

    # luc kep: goc vs toi uu
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, w in zip(axs, opt.WS):
        for q, tr, c, lb in ((core.BASE, B, "0.5", "new design"), (p, T, "tab:orange", "Toi uu")):
            g = grip.grip_curve(q, w, tr, Tmax=opt.TREF * 1.05, dq=np.radians(1.0), nmax=200)
            ax.plot(g[:, 0], g[:, 1], color=c, lw=2, label=lb)
        ax.set_title(f"Vat rong {w} mm"); ax.set_xlabel("Luc cap T (k/mm)"); ax.grid(alpha=.3)
    axs[0].set_ylabel("Luc kep F (k/mm)"); axs[0].legend()
    fig.tight_layout(); fig.savefig(f"{tag}_lucKep.png", dpi=130)

    f = plt.figure(figsize=(6, 4.5)); a3 = f.add_subplot(projection="3d")
    def upd(n):
        a3.cla(); d3(a3, p, P, n, "tab:orange", f"rut cap {s[n]:.0f} mm, khe {max(gap[n], 0):.0f} mm")
    animation.FuncAnimation(f, upd, frames=range(0, len(s), 4)).save(f"{tag}.gif", writer="pillow", fps=12)
    print("Da luu:", f"{tag}.svg, {tag}_overview.png, {tag}_lucKep.png, {tag}.gif")
