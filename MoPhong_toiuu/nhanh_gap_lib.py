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


