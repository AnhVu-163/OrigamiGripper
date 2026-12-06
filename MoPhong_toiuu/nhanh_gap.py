"""Liet ke moi nhanh gap tu tam phang, so nang luong tai cung do rut cap: python nhanh_gap.py"""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import core, embrace as em
p = json.load(open("embrace_gon.json"))["p"]; em.setp(p)
d = np.degrees
_rho0 = em.rho_of


def rho_s(sg):
    def f(P, phi):
        a, b, gam = em.G["a"], em.G["b"], em.G["gam"]
        l = np.hypot(a, b); e = (P["A"] - P["B"]) / l
        ck = (-a * np.cos(gam) + b * np.sin(gam)) / l
        R = np.hypot(e[:, 0], e[:, 2])
        rhs = -(ck - e[:, 1] * np.sin(gam)) / np.cos(gam) / np.maximum(R, 1e-12)
        ok = np.abs(rhs) <= 1
        r = np.arctan2(e[:, 2], e[:, 0]) + sg * np.arccos(np.clip(rhs, -1, 1)) - phi
        r = (r + np.pi) % (2 * np.pi) - np.pi
        return r, ok
    return f


def half(t1, psi, br, sg):
    """Nang luong rieng 1 ngon + goc, cho 1 lua chon nhanh A (br) va nghiem rho (sg)."""
    P, phi, ok = core.pose(p, t1, psi, branch=br)
    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    em.rho_of = rho_s(sg)
    F = em.folds2(P, t1, psi, phi)
    rho, ok2 = em.rho_of(P, phi)
    em.rho_of = _rho0
    Ef = sum(.5 * 2 * F[c] ** 2 for c in ("AC", "AD", "CD", "DE", "BC", "AB", "BX")) + .5 * F["CC"] ** 2 + .5 * F["BB"] ** 2
    return Ef, phi, rho, ok & ok2, F


g = np.radians(np.linspace(-70, 70, 561))
t1, psi = [a.ravel() for a in np.meshgrid(g, g)]
Dy, Dz = p["gy"] + p["b"] * np.cos(t1), p["b"] * np.sin(t1)
Ey, Ez = Dy + 2 * p["b"] * np.cos(psi), Dz + 2 * p["b"] * np.sin(psi)
s = 2 * np.hypot(p["gy"] + 3 * p["b"] - p["yg"], p["H"]) - 2 * np.hypot(Ey - p["yg"], p["H"] - Ez)
Esh = t1 ** 2 + (t1 - psi) ** 2                     # CI, DG: 1/2*2*(...)
res = {(br, sg): half(t1, psi, br, sg) for br in (-1, 1) for sg in (-1, 1)}
names = {}
print("Moi nhanh (ca 2 ngon giong nhau): nang luong nho nhat tai do rut s (don vi k), goc phi / rho do")
tab = {}
for sv in (1, 2, 3, 5, 10, 20, 30):
    m = np.abs(s - sv) < .12
    rows = []
    for key, (Ef, phi, rho, ok, F) in res.items():
        # chia loai theo dau: ngon xuong/len, dot ngoai vao/ra
        for fs in (1, -1):
            for rs in (1, -1):
                k = m & ok & (fs * phi > 0) & (fs * rho >= -1e-3 if rs == 1 else fs * rho < -1e-3) & (np.abs(phi) < 2.6) & (np.abs(rho) < 2.6)
                if not k.any():
                    continue
                E = Esh + 2 * Ef
                i = np.where(k)[0][np.argmin(E[k])]
                rows.append((E[i], fs, rs, key, d(phi[i]), d(rho[i]), d(t1[i]), d(psi[i])))
    best = {}
    for r in sorted(rows, key=lambda x: x[0]):
        best.setdefault((r[1], r[2]), r)
    print(f"s={sv}")
    for (fs, rs), r in best.items():
        print(f"   ngon {'xuong' if fs>0 else 'LEN  '} dot ngoai {'vao' if rs>0 else 'RA '}: E={r[0]:.4f}  phi {r[4]:.1f} rho {r[5]:.1f} t1 {r[6]:.1f} psi {r[7]:.1f} nhanhA {r[3]}")
