import json, numpy as np, core, grip
p = json.load(open('best_sau.json'))['p']
a, b = p['a'], p['b']; l = np.hypot(a, b)
T = core.trace(p)
s, t1, psi, phi, gap, _ = T.T
P, _, _ = core.pose(p, t1, psi)
F = core.folds(P, t1, psi, phi)
e = (P['A'] - P['B']) / l
def theta(gam, sign):
    ck = (-a*np.cos(gam) + b*np.sin(gam)) / l
    R = np.hypot(e[:,0], e[:,2]); pe = np.arctan2(e[:,2], e[:,0])
    rhs = -(ck - e[:,1]*np.sin(gam)) / np.cos(gam) / R
    return pe + sign*np.arccos(np.clip(rhs, -1, 1)), np.abs(rhs) <= 1
print('s, phi, foldBC')
idx = np.linspace(0, len(s)-1, 7).astype(int)
print(np.round(s[idx],1)); print('phi', np.degrees(phi[idx]).round(0)); print('BC', np.degrees(F['BC'][idx]).round(0))
print('alpha',np.degrees(np.arctan2(b,a)).round(1))
for gd in (0, 25, 31, 35, 40, 50, 60, 70, 80):
    for sg in (1, -1):
        th, ok = theta(np.radians(gd), sg)
        print('gamma', gd, 'sign', sg, 'rho=', np.degrees(th-phi)[idx].round(0), 'ok', bool(ok.all()))
