"""Mo phong gap origami cung tu ban ve SVG -> GIF.

    python mo_phong_svg.py mau.svg                  # ra mau.gif canh file SVG
    python mo_phong_svg.py mau.svg -o ra.gif --H 60 --smax 80

Quy uoc mau net (doi bang --mau "#ff00ff=F,#00ff00=B"):
    do   (#ff0000)  M  nep nui          xanh (#0000ff)  V  nep thung
    tim  (#ff00ff)  F  nep tu do (chieu gap do co cau quyet dinh)
    den  (#000000)  B  mep cat / bien   vang (#ffff00)  -  duong cheo danh dau tam cung, bo qua
Mo hinh: moi tam (mat) la vat cung, nep la ban le. Tam chua tam ban ve duoc giu co dinh.
Cap keo: moi mep bien xa nhat theo truc y (tren, duoi) co 1 diem buoc o trung diem, cap di len diem dan
o do cao H phia tren tam co dinh. Moi buoc rut cap, chon trang thai co nang luong gap nho nhat
E = 1/2 * sum(goc nep^2), voi rang buoc dong kin tai moi dinh trong va dieu kien chieu nep M/V.
"""
import argparse, math, os, re, sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares

sys.stdout.reconfigure(encoding="utf-8")

MAC_DINH = {"#ff0000": "M", "#0000ff": "V", "#ff00ff": "F", "#000000": "B", "#1a1a1a": "B", "#ffff00": "-"}


# ============================================================ doc SVG
def _mat(a, b, c, d, e, f):
    return np.array([[a, c, e], [b, d, f], [0, 0, 1.0]])


def parse_transform(s):
    M = np.eye(3)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", s or ""):
        v = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", args)]
        if name == "matrix":
            T = _mat(*v)
        elif name == "translate":
            T = _mat(1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale":
            T = _mat(v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            a = math.radians(v[0]); c, s_ = math.cos(a), math.sin(a)
            T = _mat(c, s_, -s_, c, 0, 0)
            if len(v) == 3:
                T = _mat(1, 0, 0, 1, v[1], v[2]) @ T @ _mat(1, 0, 0, 1, -v[1], -v[2])
        else:
            T = np.eye(3)
        M = M @ T
    return M


def style_of(el):
    st = {}
    for kv in (el.get("style") or "").split(";"):
        if ":" in kv:
            k, v = kv.split(":", 1); st[k.strip()] = v.strip()
    for k in ("stroke",):
        if el.get(k) and k not in st:
            st[k] = el.get(k)
    return st


def norm_color(c):
    if not c or c == "none":
        return None
    c = c.strip().lower()
    names = {"red": "#ff0000", "blue": "#0000ff", "black": "#000000", "magenta": "#ff00ff", "fuchsia": "#ff00ff", "yellow": "#ffff00"}
    c = names.get(c, c)
    if re.fullmatch(r"#[0-9a-f]{3}", c):
        c = "#" + "".join(ch * 2 for ch in c[1:])
    m = re.fullmatch(r"rgb\((\d+),\s*(\d+),\s*(\d+)\)", c)
    if m:
        c = "#%02x%02x%02x" % tuple(int(x) for x in m.groups())
    return c


def path_points(d):
    """Tach lenh path thanh cac duong gap khuc (chi lay diem dau-cuoi cua duong cong)."""
    tok = re.findall(r"[MmLlHhVvZzCcSsQqTtAa]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)
    i, cmd, cur, start, polys, poly = 0, None, np.zeros(2), np.zeros(2), [], []
    npar = dict(M=2, L=2, H=1, V=1, C=6, S=4, Q=4, T=2, A=7, Z=0)
    while i < len(tok):
        t = tok[i]
        if re.fullmatch(r"[A-Za-z]", t):
            cmd = t; i += 1
            if cmd in "Zz":
                if poly:
                    poly.append(start.copy()); polys.append(poly); poly = []
                cur = start.copy()
                continue
        n = npar[cmd.upper()]
        v = [float(x) for x in tok[i:i + n]]; i += n
        rel = cmd.islower()
        C = cmd.upper()
        if C == "M":
            if poly:
                polys.append(poly)
            cur = cur + v if rel else np.array(v); start = cur.copy(); poly = [cur.copy()]
            cmd = "l" if rel else "L"
            continue
        if C == "H":
            cur = np.array([cur[0] + v[0] if rel else v[0], cur[1]])
        elif C == "V":
            cur = np.array([cur[0], cur[1] + v[0] if rel else v[0]])
        else:
            q = np.array(v[-2:]); cur = cur + q if rel else q
        poly.append(cur.copy())
    if poly:
        polys.append(poly)
    return polys


def read_svg(fn):
    root = ET.parse(fn).getroot()
    segs = []

    def walk(el, M):
        M = M @ parse_transform(el.get("transform"))
        tag = el.tag.split("}")[-1]
        col = norm_color(style_of(el).get("stroke"))
        polys = []
        if tag == "path":
            polys = path_points(el.get("d", ""))
        elif tag == "line":
            polys = [[np.array([float(el.get("x1", 0)), float(el.get("y1", 0))]), np.array([float(el.get("x2", 0)), float(el.get("y2", 0))])]]
        elif tag in ("polyline", "polygon"):
            v = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", el.get("points", ""))]
            pl = [np.array(v[k:k + 2]) for k in range(0, len(v), 2)]
            polys = [pl + ([pl[0]] if tag == "polygon" else [])]
        elif tag == "rect":
            x, y, w, h = (float(el.get(k, 0)) for k in ("x", "y", "width", "height"))
            polys = [[np.array(p) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y))]]
        for pl in polys:
            pts = [(M @ np.r_[p, 1])[:2] for p in pl]
            for a, b in zip(pts[:-1], pts[1:]):
                if np.linalg.norm(b - a) > 1e-9:
                    segs.append((a, b, col))
        for ch in el:
            walk(ch, M)

    walk(root, np.eye(3))
    return segs


# ============================================================ do thi phang
class Pattern:
    def __init__(self, segs, colmap, tol):
        S = []
        unknown = set()
        for a, b, c in segs:
            k = colmap.get(c)
            if k is None:
                unknown.add(c); k = "B"
            if k == "-":
                continue
            S.append((np.array([a[0], -a[1]]), np.array([b[0], -b[1]]), k))     # lat truc y: nhin tu +z
        if unknown:
            print("Canh bao: mau chua biet, coi la bien:", sorted(str(u) for u in unknown))
        # gop dinh
        V = []

        def vid(p):
            for i, q in enumerate(V):
                if np.linalg.norm(p - q) < tol:
                    return i
            V.append(p.copy()); return len(V) - 1

        E = [(vid(a), vid(b), k) for a, b, k in S]
        # giao nhau va dinh nam tren canh -> cat canh
        changed = True
        while changed:
            changed = False
            for ei, (i, j, k) in enumerate(E):
                a, b = V[i], V[j]; d = b - a; L2 = d @ d
                for m, q in enumerate(V):
                    if m in (i, j):
                        continue
                    t = (q - a) @ d / L2
                    if 1e-6 < t < 1 - 1e-6 and np.linalg.norm(a + t * d - q) < tol:
                        E[ei] = (i, m, k); E.append((m, j, k)); changed = True; break
                if changed:
                    break
            if changed:
                continue
            for e1 in range(len(E)):
                for e2 in range(e1 + 1, len(E)):
                    i, j, k1 = E[e1]; m, n, k2 = E[e2]
                    if len({i, j, m, n}) < 4:
                        continue
                    p, r, q, s_ = V[i], V[j] - V[i], V[m], V[n] - V[m]
                    den = r[0] * s_[1] - r[1] * s_[0]
                    if abs(den) < 1e-12:
                        continue
                    t = ((q - p)[0] * s_[1] - (q - p)[1] * s_[0]) / den
                    u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
                    if 1e-6 < t < 1 - 1e-6 and 1e-6 < u < 1 - 1e-6:
                        x = vid(p + t * r); changed = True
                        E[e1] = (i, x, k1); E[e2] = (m, x, k2); E += [(x, j, k1), (x, n, k2)]
                        break
                if changed:
                    break
        # bo canh trung
        seen = {}
        for i, j, k in E:
            key = (min(i, j), max(i, j))
            if key not in seen or seen[key] == "B":
                seen[key] = k
        self.V = np.array(V)
        self.E = [(i, j, k) for (i, j), k in seen.items() if i != j]
        self._faces()

    def _faces(self):
        V = self.V
        adj = {i: [] for i in range(len(V))}
        for i, j, _ in self.E:
            adj[i].append(j); adj[j].append(i)
        # bo canh treo
        while True:
            dang = [i for i, n in adj.items() if len(n) == 1]
            if not dang:
                break
            for i in dang:
                for j in adj[i]:
                    adj[j].remove(i)
                adj[i] = []
            print(f"Canh bao: bo {len(dang)} canh treo (khong thuoc tam nao)")
        order = {i: sorted(n, key=lambda j: math.atan2(*(V[j] - V[i])[::-1])) for i, n in adj.items()}
        used, faces = set(), []
        for i in adj:
            for j in adj[i]:
                if (i, j) in used:
                    continue
                f, a, b = [], i, j
                while (a, b) not in used:
                    used.add((a, b)); f.append(a)
                    nb = order[b]; k = nb.index(a)
                    a, b = b, nb[(k - 1) % len(nb)]
                P = V[f]; area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
                if area > 1e-9:
                    faces.append(f)
        self.F = faces
        self.edge_faces = {}
        for fi, f in enumerate(faces):
            for a, b in zip(f, f[1:] + f[:1]):
                self.edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
        self.kind = {(min(i, j), max(i, j)): k for i, j, k in self.E}
        self.creases = [(e, fs) for e, fs in self.edge_faces.items() if len(fs) == 2 and self.kind.get(e, "B") != "B"]
        bad = [e for e, fs in self.edge_faces.items() if len(fs) == 2 and self.kind.get(e) == "B"]
        if bad:
            print(f"Canh bao: {len(bad)} net bien nam giua 2 tam -> coi la vet cat, hai tam khong noi nhau")


# ============================================================ dong hoc
def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def rot(u, th):
    u = u / np.linalg.norm(u); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class Model:
    def __init__(self, pat, root=None):
        self.p = pat
        V = pat.V
        self.cent = np.array([V[f].mean(0) for f in pat.F])
        if root is None:
            c = (V.min(0) + V.max(0)) / 2
            inside = [fi for fi, f in enumerate(pat.F) if self._inside(V[f], c)]
            area = lambda f: abs(0.5 * np.sum(V[f][:, 0] * np.roll(V[f][:, 1], -1) - np.roll(V[f][:, 0], -1) * V[f][:, 1]))
            root = inside[0] if inside else max(range(len(pat.F)), key=lambda i: area(pat.F[i]))
        self.root = root
        # cay khung qua cac nep
        nb = {i: [] for i in range(len(pat.F))}
        for e, (f, g) in pat.creases:
            nb[f].append((g, e)); nb[g].append((f, e))
        self.tree, seen, queue = [], {root}, [root]
        while queue:
            f = queue.pop(0)
            for g, e in nb[f]:
                if g not in seen:
                    seen.add(g); queue.append(g); self.tree.append((f, g, e))
        if len(seen) < len(pat.F):
            print(f"Canh bao: {len(pat.F) - len(seen)} tam khong noi voi tam goc, se bo qua")
        self.alive = seen
        tree_e = {e for _, _, e in self.tree}
        self.loops = [(e, fs) for e, fs in pat.creases if e not in tree_e and fs[0] in seen and fs[1] in seen]
        self.axis = []
        for f, g, (i, j) in self.tree:
            a, b = V[i], V[j]
            if cross2(b - a, self.cent[g] - a) < 0:      # tam con nam ben trai truc -> goc + la nep thung
                a, b = b, a
            self.axis.append((np.r_[a, 0.0], np.r_[b - a, 0.0]))
        self.sign = {}
        for e, fs in pat.creases:
            self.sign[e] = {"M": -1, "V": 1}.get(pat.kind[e], 0)

    @staticmethod
    def _inside(P, c):
        n, ins = len(P), False
        for k in range(n):
            a, b = P[k], P[(k + 1) % n]
            if (a[1] > c[1]) != (b[1] > c[1]) and c[0] < a[0] + (c[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                ins = not ins
        return ins

    def frames(self, th):
        R = {self.root: (np.eye(3), np.zeros(3))}
        for (f, g, e), (a, u), t in zip(self.tree, self.axis, th):
            Rf, tf = R[f]; Q = rot(u, t)
            R[g] = (Rf @ Q, Rf @ (a - Q @ a) + tf)
        return R

    def place(self, R, f, p2):
        Rf, tf = R[f]; return Rf @ np.r_[p2, 0.0] + tf

    def fold_angles(self, R):
        """Goc gap co dau cua moi nep: + la nep thung (nhin tu mat tren ban ve)."""
        out = {}
        V = self.p.V
        for e, (f, g) in self.p.creases:
            if f not in R or g not in R:
                continue
            i, j = e; a, b = V[i], V[j]
            if cross2(b - a, self.cent[f] - a) > 0:       # f nam trai truc a->b
                a, b = b, a
            # luc nay f nam ben phai, g ben trai truc a->b: goc + khi g quay len (thung)
            u = R[f][0] @ np.r_[b - a, 0]; u /= np.linalg.norm(u)
            nf, ng = R[f][0][:, 2], R[g][0][:, 2]
            out[e] = math.atan2(np.cross(nf, ng) @ u, nf @ ng)
        return out


# ============================================================ mo phong
def simulate(model, H, yg, ds, smax, wmv=300.0, chan=1.0, verbose=True):
    pat = model.p; V = pat.V
    rootc = model.cent[model.root]
    # diem buoc cap: trung diem 2 mep bien xa nhat theo y
    bnd = [(e, fs[0]) for e, fs in pat.edge_faces.items() if len(fs) == 1 and fs[0] in model.alive]
    mid = lambda e: (V[e[0]] + V[e[1]]) / 2
    top = max(bnd, key=lambda x: mid(x[0])[1]); bot = min(bnd, key=lambda x: mid(x[0])[1])
    anchors = [(mid(top[0]), top[1]), (mid(bot[0]), bot[1])]
    guides = [np.r_[rootc[0], rootc[1] + np.sign(p[1] - rootc[1]) * yg, H] for p, _ in anchors]
    left = min(bnd, key=lambda x: mid(x[0])[0]); right = max(bnd, key=lambda x: mid(x[0])[0])
    L0 = sum(np.linalg.norm(np.r_[p, 0] - G) for (p, _), G in zip(anchors, guides))

    def cable(R):
        return L0 - sum(np.linalg.norm(model.place(R, f, p) - G) for (p, f), G in zip(anchors, guides))

    def gap(R):
        return np.linalg.norm(model.place(R, left[1], mid(left[0])) - model.place(R, right[1], mid(right[0])))

    loops = model.loops
    cmin = math.radians(chan)

    def resid(th, s_t):
        R = model.frames(th)
        A = model.fold_angles(R)
        r = [np.array(list(A.values()))]                               # nang luong gap
        cl = []
        for (i, j), (f, g) in loops:
            for v in (i, j):
                cl.append(model.place(R, f, V[v]) - model.place(R, g, V[v]))
        r.append(300 * np.concatenate(cl) if cl else np.zeros(0))
        r.append([300 * (cable(R) - s_t)])
        r.append([wmv * max(0.0, cmin - model.sign[e] * A[e]) for e in A if model.sign[e]])   # chan mot chieu: nep M/V gap dung chieu, toi thieu `chan` do
        return np.concatenate([np.atleast_1d(x) for x in r])

    th = np.array([2 * cmin * model.sign[e] for _, _, e in model.tree])
    g0 = None; hist = []
    s_t = 0.0
    while s_t <= smax + 1e-9:
        sol = least_squares(resid, th, args=(s_t,), xtol=1e-10, ftol=1e-10, max_nfev=400)
        th = sol.x; R = model.frames(th)
        err = max((np.linalg.norm(model.place(R, f, V[v]) - model.place(R, g, V[v])) for (i, j), (f, g) in loops for v in (i, j)), default=0.0)
        A = model.fold_angles(R)
        gp = gap(R); g0 = gp if g0 is None else g0
        amax = max(abs(a) for a in A.values())
        hist.append(dict(s=cable(R), gap=gp, err=err, th=th.copy(), amax=math.degrees(amax)))
        if verbose and len(hist) % 20 == 1:
            print(f"  rut {hist[-1]['s']:6.2f} mm | khe {gp:6.1f} mm | sai so dong kin {err:.3f} mm | nep lon nhat {math.degrees(amax):5.1f}°")
        if err > 0.5:
            print(f"Dung: khong giu duoc rang buoc dong kin (sai so {err:.2f} mm) o rut cap {s_t:.1f} mm"); hist.pop(); break
        if amax > math.radians(178):
            print("Dung: co nep gap gan 180°"); break
        if gp < 1.0 or (len(hist) > 5 and gp > hist[-2]["gap"] + 0.5 and gp < g0 * 0.6):
            print("Dung: hai dau ngon da cham nhau / bat dau mo lai"); break
        s_t += ds
    return hist, anchors, guides, (left, right)


# ============================================================ ve GIF
def render(model, hist, guides, anchors, out, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    pat = model.p; V = pat.V
    COL = dict(M="#d62728", V="#1f4fd8", F="#b000b5", B="#333333")
    span = np.ptp(V, axis=0).max()
    c = model.cent[model.root]
    fig = plt.figure(figsize=(7, 6)); ax = fig.add_axes([0, 0, 1, .92], projection="3d")
    title = fig.text(.5, .95, "", ha="center", fontsize=13)
    idx = list(range(len(hist)))
    seq = [0] * 6 + idx + [idx[-1]] * 10 + idx[::-1]
    step = max(1, len(seq) // 160)
    seq = seq[::step]

    def draw(k):
        h = hist[k]; R = model.frames(h["th"]); ax.cla()
        polys = [[model.place(R, fi, V[v]) for v in pat.F[fi]] for fi in model.alive]
        ax.add_collection3d(Poly3DCollection(polys, facecolor="#f8c98a", edgecolor="none", alpha=.85))
        segs, cols = [], []
        for (i, j), fs in pat.edge_faces.items():
            fi = fs[0]
            if fi not in model.alive:
                continue
            segs.append([model.place(R, fi, V[i]), model.place(R, fi, V[j])]); cols.append(COL[pat.kind.get((i, j), "B")])
        ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=1.6))
        for (p, f), G in zip(anchors, guides):
            P = model.place(R, f, p); ax.plot(*zip(P, G), color="#1baf7a", lw=1.2)
        ax.scatter(*zip(*guides), color="k", s=12)
        ax.set_xlim(c[0] - span / 2, c[0] + span / 2); ax.set_ylim(c[1] - span / 2, c[1] + span / 2)
        ax.set_zlim(-span / 2, span / 2); ax.set_box_aspect((1, 1, 1)); ax.view_init(22, -60); ax.set_axis_off()
        title.set_text(f"rút cáp {h['s']:.0f} mm, khe {h['gap']:.0f} mm")

    an = animation.FuncAnimation(fig, lambda k: draw(seq[k]), frames=len(seq))
    an.save(out, writer="pillow", fps=fps, dpi=80)
    draw(idx[-1]); fig.savefig(out[:-4] + "_cuoi.png", dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Mo phong gap origami tu SVG -> GIF")
    ap.add_argument("svg"); ap.add_argument("-o", "--out")
    ap.add_argument("--H", type=float, default=60.0, help="do cao diem dan cap tren tam co dinh (mm)")
    ap.add_argument("--yg", type=float, default=0.0, help="diem dan lech ra 2 ben theo y (mm), 0 = 1 diem o tam")
    ap.add_argument("--ds", type=float, default=0.5, help="buoc rut cap (mm)")
    ap.add_argument("--smax", type=float, default=120.0, help="rut cap toi da (mm)")
    ap.add_argument("--tol", type=float, default=0.05, help="sai so gop dinh (don vi SVG)")
    ap.add_argument("--mau", default="", help='them/doi quy uoc mau, vd "#00ff00=V,#888888=B"; loai: M V F B -')
    ap.add_argument("--chan", type=float, default=1.0, help="goc toi thieu (do) cua nep M/V: chan mot chieu chon dung nhanh gap")
    ap.add_argument("--fps", type=int, default=12)
    a = ap.parse_args()
    colmap = dict(MAC_DINH)
    for kv in filter(None, a.mau.split(",")):
        k, v = kv.split("="); colmap[norm_color(k)] = v.strip()
    segs = read_svg(a.svg)
    pat = Pattern(segs, colmap, a.tol)
    n = {k: sum(1 for e, _ in pat.creases if pat.kind[e] == k) for k in "MVF"}
    print(f"Doc {len(segs)} net -> {len(pat.V)} dinh, {len(pat.F)} tam, nep: {n['M']} nui, {n['V']} thung, {n['F']} tu do")
    model = Model(pat)
    print(f"Tam co dinh: tam {model.root} (chua tam ban ve), {len(model.tree)} nep trong cay, {len(model.loops)} nep khep vong")
    hist, anchors, guides, _ = simulate(model, a.H, a.yg, a.ds, a.smax, chan=a.chan)
    out = a.out or os.path.splitext(a.svg)[0] + ".gif"
    render(model, hist, guides, anchors, out, a.fps)
    h = hist[-1]
    print(f"Ket qua: rut cap {h['s']:.1f} mm, khe {hist[0]['gap']:.0f} -> {h['gap']:.0f} mm, sai so dong kin lon nhat {max(x['err'] for x in hist):.3f} mm")
    print("Da luu", out)


if __name__ == "__main__":
    main()
