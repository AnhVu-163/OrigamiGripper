import json, numpy as np, core
p = json.load(open('best_sau.json'))['p']
a, b = p['a'], p['b']; l = np.hypot(a, b); H = p['H']
def rho(P, phi, gam):
    e = (P['A'] - P['B']) / l
    ck = (-a*np.cos(gam) + b*np.sin(gam)) / l
    R = np.hypot(e[:,0], e[:,2]); pe = np.arctan2(e[:,2], e[:,0])
    rhs = -(ck - e[:,1]*np.sin(gam)) / np.cos(gam) / R
    return pe - (-1)*np.arccos(np.clip(rhs,-1,1))*1 - phi, np.abs(rhs)<=1
T = core.trace(p)
for phi_d in (50, 70, 90):
    i = np.argmin(abs(np.degrees(T[:,3])-phi_d)); t10, psi0 = T[i,1], T[i,2]
    # quet t1, tim psi giu phi co dinh
    print('phi', phi_d, 'tren quy dao tu do: t1 %.0f psi %.0f s %.1f'%(np.degrees(t10),np.degrees(psi0),T[i,0]))
    from scipy.optimize import brentq
    for dt in (0, 5, 10, 15, 20, 30, 40):
        t1 = t10 + np.radians(dt)
        f = lambda ps: core.pose(p, np.array([t1]), np.array([ps]))[1][0] - np.radians(phi_d)
        try:
            ps = brentq(f, psi0-0.8, psi0+0.8)
        except Exception as ex:
            print('   dt',dt,'khong nghiem'); continue
        P, ph, ok = core.pose(p, np.array([t1]), np.array([ps]))
        Lc = 2*np.hypot(P['E'][0,1], H-P['E'][0,2]); s = 2*np.hypot(p['gy']+3*b, H)-Lc
        Fd = core.folds(P, np.array([t1]), np.array([ps]), ph)
        out = ['%d:%.0f'%(g, np.degrees(rho(P, ph, np.radians(g))[0][0])) for g in (70,80,85)]
        print('   dt %2d t1 %.0f psi %.0f s %.1f BC %.0f  rho(gamma:deg) %s'%(dt,np.degrees(t1),np.degrees(ps),s,np.degrees(Fd['BC'][0]),out))
