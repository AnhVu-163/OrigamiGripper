"""Tim bo nep can chan mot chieu de chi con duong thiet ke: python chan_mot_chieu.py"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import core, embrace as em, finalize_embrace as fe
from nhanh_gap_lib import p, rho_s, d, _rho0

T = fe.trace(p); em.setp(p)
st = em.state(p, T[:, 1], T[:, 2])
L0 = 2 * np.hypot(p["gy"] + 3 * p["b"] - p["yg"], p["H"])
CR = ("AC", "AD", "CD", "DE", "BC", "AB", "BX")


def scan(sv, ks=None, step=.05):
    """Moi cau hinh doc duong dong muc do rut cap sv, ca 4 to hop nhanh. Tra ve dict mang."""
    ks = ks or {}
    w = lambda c: ks.get(c, 1.0)
    tt = np.radians(np.arange(-85, 110, step))
    a, b, okc = core.psi_from_cable(p, tt, (L0 - sv) / 2)
    out = []
    for ps in (a, b):
        for br in (-1, 1):
            for sg in (-1, 1):
                P, phi, ok = core.pose(p, tt, ps, branch=br)
                phi = (phi + np.pi) % (2 * np.pi) - np.pi
                em.rho_of = rho_s(sg)
                F = em.folds2(P, tt, ps, phi)
                rho, ok2 = em.rho_of(P, phi)
                em.rho_of = _rho0
                E = w("CI") * tt ** 2 + w("DG") * (tt - ps) ** 2 + 2 * (sum(w(c) * F[c] ** 2 for c in CR) + .5 * w("CC") * F["CC"] ** 2 + .5 * w("BB") * F["BB"] ** 2)
                m = ok & ok2 & okc & (np.abs(phi) < 2.7) & (np.abs(rho) < 2.7)
                out.append(np.c_[E, tt, ps, phi, rho, np.full_like(tt, br), np.full_like(tt, sg)][m])
    return np.vstack(out)


def best(A, lim):
    """lim: dict {'CI':a, 'CC':b, 'BB':c} goc nho nhat cho phep (rad)."""
    m = np.ones(len(A), bool)
    if "CI" in lim: m &= A[:, 1] >= lim["CI"]
    if "CC" in lim: m &= A[:, 3] >= lim["CC"]
    if "BB" in lim: m &= A[:, 4] >= lim["BB"]
    if "DG" in lim: m &= A[:, 1] - A[:, 2] >= lim["DG"]
    return A[m][np.argmin(A[m, 0])] if m.any() else None


if __name__ == "__main__":
    i0 = int(np.argmin(abs(T[:, 0] - 3)))
    h = dict(CI=T[i0, 1], CC=st["phi"][i0], BB=st["th"][i0] - st["phi"][i0])
    print("goc cho (s=3):", {k: round(d(v), 2) for k, v in h.items()})
    sets = {"khong chan": [], "CI": ["CI"], "CC": ["CC"], "CI+CC": ["CI", "CC"], "CI+BB": ["CI", "BB"], "CI+CC+BB": ["CI", "CC", "BB"]}
    S = (4, 6, 10, 15, 20, 30, 40, 50)
    print("phi dat duoc (do) tai do rut s, gia tri trong ngoac la phi thiet ke")
    print(" " * 12 + " ".join(f"s{v:<8}" for v in S))
    tgt = {v: st["phi"][int(np.argmin(abs(T[:, 0] - v)))] for v in S}
    scans = {v: scan(v) for v in S}
    print(f"{'thiet ke':12s}" + " ".join(f"{d(tgt[v]):<9.1f}" for v in S))
    for nm, keys in sets.items():
        lim = {k: h[k] for k in keys}
        row = []
        for v in S:
            r = best(scans[v], lim)
            row.append("-" if r is None else f"{d(r[3]):.1f}/{d(r[1]):.0f}/{d(r[4]):.0f}")
        print(f"{nm:12s}" + " ".join(f"{x:<9s}" for x in row))
    print("(moi o: phi/t1/rho)")
    # do ben: sai so goc chan va do cung nep
    rng = np.random.default_rng(1)
    bad = 0; worst = 0; N = 60
    names = ("AC", "AD", "CD", "DE", "BC", "AB", "BX", "CI", "DG", "CC", "BB")
    for n in range(N):
        ks = {c: rng.uniform(.6, 1.4) for c in names}
        lim = {k: h[k] + np.radians(rng.uniform(-2, 2)) for k in ("CI", "CC", "BB")}
        for v in (6, 15, 30, 45):
            A = scan(v, ks, step=.2)
            r = best(A, lim)
            tg = st["phi"][int(np.argmin(abs(T[:, 0] - v)))]
            e = abs(r[3] - tg); worst = max(worst, e)
            if e > np.radians(8) or r[1] < 0 or r[3] < 0 or r[4] < 0:
                bad += 1
    print(f"Thu {N} mau: do cung nep ±40%, goc chan ±2 do, sai nhanh {bad}/{N*4} lan, lech phi lon nhat {d(worst):.1f} do")
    # bang goc cho moi nep
    n = int(np.argmax(em.chain(p, st["phi"], st["th"])[2][:, 0] <= 2.0))
    F = em.folds2(st["P"], T[:, 1], T[:, 2], st["phi"])
    print("MV", fe.mv_geo(p, T))
    print("nep  cho   max")
    for k, v in F.items():
        print(f"{k:3s} {d(v[i0]):6.1f} {d(v[:n+1][np.argmax(abs(v[:n+1]))]):6.1f}")
