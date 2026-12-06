"""Hinh hoc cap cho bo lien ket servo - origami (ban gon H=30, yg=24): python lien_ket_cap.py
Tinh duong cap E -> con lan -> tang, goc roi tang, chieu dai cap, goc servo; xuat LienKet/cap.json va OBJ tam o 2 tu the."""
import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
import core, embrace as em, finalize_embrace as fe

R, RY, RZ, RR = 10.0, 20.0, 30.0, 4.5          # tang Ø20 (tam day cap), con lan 603ZZ Ø9
ZD = RZ + RR + R                                # 44.5: day tang ngang dinh con lan
HOME = 3.0
p = json.load(open("embrace_gon.json"))["p"]; em.setp(p)
T = fe.trace(p)
st = em.state(p, T[:, 1], T[:, 2])
tip = em.chain(p, st["phi"], st["th"])[2]
n = int(np.argmax(tip[:, 0] <= 2.0))
i0 = int(np.argmin(abs(T[:, 0] - HOME)))


def tan_from_point(P, c, r):
    d = c - P; L = np.linalg.norm(d); a = np.arctan2(d[1], d[0]); b = np.arcsin(r / L); t = np.sqrt(L * L - r * r)
    return [P + t * np.array([np.cos(a + s * b), np.sin(a + s * b)]) for s in (1, -1)]


def path_plus(E):
    """Nhanh +y: E -> mat ngoai con lan (+20, 30), vong qua dinh -> dinh tang. Tra ve diem va chieu dai."""
    Pp = np.array([E[1], E[2]]); c1 = np.array((RY, RZ)); c2 = np.array((0, ZD))
    a = max(tan_from_point(Pp, c1, RR), key=lambda q: q[0])
    d = c2 - c1; L = np.linalg.norm(d); u = d / L
    nrm = np.array([-u[1], u[0]]); nrm = nrm if nrm[1] > 0 else -nrm
    al = np.arcsin((R - RR) / L)
    nn = nrm * np.cos(al) - u * np.sin(al)
    p1, p2 = c1 + RR * nn, c2 + R * nn
    w1 = np.arctan2(*(p1 - c1)[::-1]) - np.arctan2(*(a - c1)[::-1])   # goc om tren con lan
    w1 = w1 % (2 * np.pi)
    Lc = np.linalg.norm(a - Pp) + RR * w1 + np.linalg.norm(p2 - p1)
    return np.array([Pp, a, p1, p2]), Lc, np.degrees(np.arctan2(*(p2 - c2)[::-1]))


def path_minus(E):
    Pm = np.array([-E[1], E[2]]); c1 = np.array((-RY, RZ))
    a = min(tan_from_point(Pm, c1, RR), key=lambda q: q[0])
    top = np.array((-RY, RZ + RR))
    w1 = (np.arctan2(*(a - c1)[::-1]) - np.pi / 2) % (2 * np.pi)
    Lc = np.linalg.norm(a - Pm) + RR * w1 + RY
    return np.array([Pm, a, top, (0, ZD - R)]), Lc, -90.0


out = {}
for tag, i in (("phang", 0), ("cho", i0), ("khep", n)):
    E = st["P"]["E"][i]
    pp, Lp, ap = path_plus(E); pm, Lm, am = path_minus(E)
    out[tag] = dict(s=float(T[i, 0]), E=E.tolist(), plus=pp.tolist(), minus=pm.tolist(), Lp=Lp, Lm=Lm, dep_plus=ap, dep_minus=am)
    print(f"{tag:6s} s={T[i,0]:5.1f} E=({E[1]:.1f},{E[2]:.1f}) cap+ {Lp:.2f} cap- {Lm:.2f} roi tang + {ap:.1f}°  tiep diem con lan + ({pp[1][0]:.1f},{pp[1][1]:.1f})")
# cap cat floor (z = 27 .. 29.5) o moi tu the
ys = []
for i in range(0, n + 1, 4):
    pp, _, _ = path_plus(st["P"]["E"][i])
    A, B = pp[0], pp[1]
    for z in (25.0, 27.0, 29.5):
        if (A[1] - z) * (B[1] - z) < 0:
            ys.append(A[0] + (z - A[1]) / (B[1] - A[1]) * (B[0] - A[0]))
    ys += [pp[1][0]]
print("cap qua mat san: y tu %.1f den %.1f" % (min(ys), max(ys)))
dL = out["phang"]["Lp"] - out["khep"]["Lp"]
print("rut moi nhanh khi khep %.2f mm, goc tang %.0f°; tu cho %.0f°" % (dL, np.degrees(dL / R), np.degrees((out["cho"]["Lp"] - out["khep"]["Lp"]) / R)))
out["sweep_y"] = [min(ys), max(ys)]
out["rot_total_deg"] = float(np.degrees(dL / R))
json.dump(out, open("LienKet/cap.json", "w"), indent=1)


def obj(fn, i=None, q=None):
    if q is not None:
        s1 = em.state(p, q[:1], q[1:]); P, th, k = s1["P"], s1["th"], 0
    else:
        P, th, k = st["P"], st["th"], i
    V, Tr, lab = em.mesh(p, P, th, k)
    with open(fn, "w") as f:
        for v in V:
            f.write("v %.4f %.4f %.4f\n" % tuple(v))
        cur = None
        for t, l in zip(Tr, lab):
            g = "giua" if l == "center" else l.rstrip("-1").rstrip("1")
            if g != cur:
                f.write(f"g {g}\n"); cur = g
            f.write("f %d %d %d\n" % tuple(t + 1))


obj("LienKet/tam_cho.obj", i0)
r = em.embrace(p, 60, T, Tmax=2); obj("LienKet/tam_om60.obj", q=r["q"])
s1 = em.state(p, r["q"][:1], r["q"][1:]); E = s1["P"]["E"][0]
out["om60"] = dict(s=float(s1["s"][0]), E=E.tolist(), plus=path_plus(E)[0].tolist(), minus=path_minus(E)[0].tolist())
out["cho"]["phi"] = float(np.degrees(st["phi"][i0])); out["cho"]["t1"] = float(np.degrees(T[i0, 1]))
json.dump(out, open("LienKet/cap.json", "w"), indent=1)
print("Da luu LienKet/cap.json, tam_cho.obj, tam_om60.obj")
