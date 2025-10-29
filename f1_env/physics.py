import numpy as np
G = 9.81
class Bicycle:
    def __init__(self, lf=1.2, lr=1.3, cd=0.35, cr=0.015, v_max=90.0):
        self.lf, self.lr, self.cd, self.cr, self.v_max = lf, lr, cd, cr, v_max
    def step(self, x, y, v, psi, delta, acc_cmd, mu, dt, curvature):
        delta = np.clip(delta, -0.5, 0.5)
        a_long = np.clip(acc_cmd, -12.0, 6.0)
        a_c = (v*v)*curvature
        a_total = np.hypot(a_long, a_c)
        a_max = mu*G
        if a_total > a_max + 1e-6:
            scale = a_max / a_total
            a_long *= scale
        a = a_long - self.cd*v*v - self.cr*v
        beta = np.arctan((self.lr/(self.lf+self.lr))*np.tan(delta))
        x += v*np.cos(psi+beta)*dt
        y += v*np.sin(psi+beta)*dt
        psi += (v/self.lr)*np.sin(beta)*dt
        v = np.clip(v + a*dt, 0.0, self.v_max)
        return x, y, v, psi
