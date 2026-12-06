"""Danh gia 1 thiet ke: dong hoc, chi so gripper, kiem tra va cham giua cac tam."""
import numpy as np
import core


# ---------------------------------------------------------------- luoi tam giac toan mau
def mesh(p, P, i):
    """Toan bo mau o buoc i -> (dinh, tam giac, nhan tam)."""
    q = {k: P[k][i] for k in "ABCDEL"}
    V, idx = [], {}
    for sx in (1, -1):
        for sy in (1, -1):
            for k, v in q.items():
                idx[(k, sx, sy)] = len(V); V.append(v * np.array([sx, sy, 1]))
    K = lambda n, sx=1, sy=1: idx[(n, sx, sy)]
    T, lab = [], []
    def add(poly, name):
        for j in range(1, len(poly) - 1):
            T.append((poly[0], poly[j], poly[j + 1])); lab.append(name)
    add([K("C"), K("C", -1), K("C", -1, -1), K("C", 1, -1)], "center")
    for sy in (1, -1):
        add([K("C", 1, sy), K("D", 1, sy), K("D", -1, sy), K("C", -1, sy)], f"trap{sy}")
        add([K("D", 1, sy), K("E", 1, sy), K("E", -1, sy), K("D", -1, sy)], f"strip{sy}")
        for sx in (1, -1):
            add([K("A", sx, sy), K("B", sx, sy), K("C", sx, sy)], f"ABC{sx}{sy}")
            add([K("A", sx, sy), K("C", sx, sy), K("D", sx, sy)], f"ACD{sx}{sy}")
            add([K("A", sx, sy), K("D", sx, sy), K("E", sx, sy)], f"ADE{sx}{sy}")
    for sx in (1, -1):
        add([K("C", sx, 1), K("B", sx, 1), K("L", sx, 1), K("L", sx, -1), K("B", sx, -1), K("C", sx, -1)], f"finger{sx}")
    return np.array(V), np.array(T), lab


def _seg_tri(p, q, a, b, c, eps=1e-9):
    e1, e2, d = b - a, c - a, q - p
    h = np.cross(d, e2); det = e1 @ h
    if abs(det) < eps:
        return False
    f = 1 / det; s = p - a; u = f * (s @ h)
    if u < eps or u > 1 - eps:
        return False
    w = np.cross(s, e1); v = f * (d @ w)
    if v < eps or u + v > 1 - eps:
        return False
    t = f * (e2 @ w)
    return eps < t < 1 - eps


def _panel_verts(T, lab):
    d = {}
    for t, l in zip(T, lab):
        d.setdefault(l, set()).update(t.tolist())
    return d


def collisions(V, T, lab):
    """Cap tam (khong chung dinh, khac tam) co dam xuyen nhau."""
    hits = set()
    n = len(T)
    pv = _panel_verts(T, lab)
    ctr = V[T].mean(1); rad = np.linalg.norm(V[T] - ctr[:, None], axis=2).max(1)
    # doi xung 2 truc: chi can xet cac tam thuoc 1/4 tren-trai voi moi tam khac
    quarter = [i for i in range(n) if lab[i] in ("center", "trap1", "strip1", "ABC11", "ACD11", "ADE11", "finger1", "K11", "prox1", "dist1")]
    for i in quarter:
        for j in range(n):
            if i == j or lab[i] == lab[j] or pv[lab[i]] & pv[lab[j]]:
                continue
            if np.linalg.norm(ctr[i] - ctr[j]) > rad[i] + rad[j]:
                continue
            A, B = V[T[i]], V[T[j]]
            if any(_seg_tri(A[u], A[(u + 1) % 3], *B) for u in range(3)) or \
               any(_seg_tri(B[u], B[(u + 1) % 3], *A) for u in range(3)):
                hits.add(tuple(sorted((lab[i], lab[j]))))
    return hits


def clearance(V, T, lab, n=7):
    """Khe ho nho nhat giua cac tam khong ke nhau (lay mau diem)."""
    w = [(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    W = np.array([(1 - u - v, u, v) for u, v in w])
    pts = np.einsum("kw,nwd->nkd", W, V[T])
    best = (np.inf, None)
    pv = _panel_verts(T, lab)
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            if lab[i] == lab[j] or pv[lab[i]] & pv[lab[j]]:
                continue
            d = np.linalg.norm(pts[i][:, None] - pts[j][None], axis=2).min()
            if d < best[0]:
                best = (d, (lab[i], lab[j]))
    return best


# ---------------------------------------------------------------- chi so
def metrics(p, kscale=None, check_collision=True, ds=0.25):
    T = core.trace(p, ds=ds, kscale=kscale)
    m = dict(ok=False, why="")
    if len(T) < 8:
        m["why"] = "khong gap duoc"; return m
    s, t1, psi, phi, gap, E = T.T
    m.update(T=T, s_end=s[-1], gap_end=gap[-1], phi_end=np.degrees(phi[-1]))
    F = core.flat(p)
    m["span"] = 2 * abs(F["L"][0])
    m["width"] = 2 * F["E"][1]
    P, _, _ = core.pose(p, t1, psi)
    Fd = core.folds(P, t1, psi, phi)
    m["fold_max"] = max(np.degrees(np.abs(v)).max() for v in Fd.values())
    m["E_end"] = E[-1]
    m["z_E"] = P["E"][:, 2].max()
    m["depth"] = -P["L"][-1, 2]
    lf_tot = p["a"] + p["lf"]
    m["G60"] = 2 * (p["gx"] + p["a"] + lf_tot * np.cos(np.radians(60)))    # khe khi ngon tay nghieng 60 do
    if gap[-1] > 0.5:
        m["why"] = f"khong khep kin (con {gap[-1]:.1f} mm)"; return m
    # loi the co hoc ds/dgap = F_kep / T_cap (dong hoc), trong vung khe 10-50 mm
    sel = (gap >= 10) & (gap <= 50)
    if sel.sum() < 3:
        m["why"] = "qua it diem trong vung kep"; return m
    m["MA"] = float(-np.polyfit(gap[sel], s[sel], 1)[0])
    m["phi40"] = float(np.degrees(np.interp(40, gap[::-1], phi[::-1])))
    # tuyen tinh vung lam viec gap > 0
    k, c = np.polyfit(s, gap, 1)
    m["R2"] = 1 - np.sum((gap - k * s - c) ** 2) / np.sum((gap - gap.mean()) ** 2)
    if check_collision:
        idxs = np.unique(np.linspace(0, len(s) - 1, 7).astype(int))
        for i in idxs:
            hits = collisions(*mesh(p, P, i))
            if hits:
                m["why"] = f"dam xuyen tai s={s[i]:.1f}: {sorted(hits)[:2]}"; m["collide_s"] = s[i]
                return m
    m["ok"] = True
    return m


if __name__ == "__main__":
    p = core.BASE
    m = metrics(p, check_collision=False)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items() if k != "T"})
    T = m["T"]; P, _, _ = core.pose(p, T[:, 1], T[:, 2])
    for i in np.linspace(0, len(T) - 1, 12).astype(int):
        V, Tr, lab = mesh(p, P, i)
        c = collisions(V, Tr, lab)
        d, pr = clearance(V, Tr, lab)
        print("s=%.1f phi=%.0f gap=%.1f  clearance %.1f %s  hits %s" % (T[i, 0], np.degrees(T[i, 3]), T[i, 4], d, pr, sorted(c)[:3]))
