"""Common coordinate conversion, Hermite ephemerides and CPU/CUDA orbit runner."""
import ctypes as ct
from datetime import date
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.integrate._ivp.dop853_coefficients import C

BASE = Path(__file__).resolve().parent
AU = 149597870.7
RE = 6378.1363
PTR = ct.c_void_p


def jd(y,m,d):
    return 2451544.5 + (date(y,m,d)-date(2000,1,1)).days


def elements_to_state(elements, sun, mu):
    a,p1,p2,q1,q2,long_deg = elements.T
    eccentricity = np.hypot(p1,p2)
    varpi, node = np.arctan2(p1,p2), np.arctan2(q1,q2)
    inc, peri = 2*np.arctan(np.hypot(q1,q2)), varpi-node
    mean_anomaly = np.deg2rad(long_deg)-varpi
    E = mean_anomaly.copy()
    for _ in range(8):
        E -= (E-eccentricity*np.sin(E)-mean_anomaly)/(1-eccentricity*np.cos(E))
    rate = np.sqrt(mu/a**3)/(1-eccentricity*np.cos(E))
    px, py = a*(np.cos(E)-eccentricity), a*np.sqrt(1-eccentricity**2)*np.sin(E)
    vx, vy = -a*np.sin(E)*rate, a*np.sqrt(1-eccentricity**2)*np.cos(E)*rate
    def rotate(x,y):
        u, v = x*np.cos(peri)-y*np.sin(peri), x*np.sin(peri)+y*np.cos(peri)
        xx = u*np.cos(node)-v*np.cos(inc)*np.sin(node)
        yy = u*np.sin(node)+v*np.cos(inc)*np.cos(node)
        zz = v*np.sin(inc)
        eps = np.deg2rad(84381.448/3600)
        return np.stack((xx,yy*np.cos(eps)-zz*np.sin(eps),yy*np.sin(eps)+zz*np.cos(eps)),axis=1)
    return np.column_stack((rotate(px,py),rotate(vx,vy))) + sun


class Ephemeris:
    def __init__(self):
        with np.load(BASE/"de440s_025d.npz") as file:
            self.t, self.p, self.v, self.mu = [file[k] for k in ("t","pos","vel","mu")]

    def at(self, times):
        step = self.t[1]-self.t[0]
        if np.min(times)<self.t[0] or np.max(times)>self.t[-1]:
            raise ValueError("outside DE440s interpolation window")
        ix = np.minimum(np.floor((times-self.t[0])/step).astype(int),len(self.t)-2)
        u = ((times-self.t[ix])/step)[:, None,None]
        p0, p1, v0, v1 = self.p[ix], self.p[ix+1], self.v[ix], self.v[ix+1]
        a = 3*(p1-p0)-step*(2*v0+v1)
        b = -2*(p1-p0)+step*(v0+v1)
        return p0+u*(step*v0+u*(a+u*b)), v0+u*(2*a+3*u*b)/step


def mesh(epoch, end, scale):
    centers = [jd(2029,4,14), jd(2036,4,14)]
    edges = {epoch,end}
    for center in centers:
        for radius in (100,15,3,1):
            edges.update(v for v in (center-radius,center+radius) if epoch<v<end)
    edges = sorted(edges)
    out = [epoch]
    for lo,hi in zip(edges,edges[1:]):
        distance = min(abs((hi+lo)/2-center) for center in centers)
        # Shared stage schedule enables reuse of interpolated perturbers across clones.
        step = .006 if distance<1 else .03 if distance<3 else .25 if distance<15 else 3.
        n = int(np.ceil((hi-lo)/(step*scale)))
        out.extend(np.linspace(lo,hi,n+1)[1:])
    return np.array(out)


class Runner:
    def __init__(self, eph, scale=1, *, roundoff="compensated", legacy_encounters=False, **case):
        start = perf_counter()
        if roundoff not in ("legacy", "strict", "compensated"):
            raise ValueError(f"Unknown floating-point mode: {roundoff}")
        folder = BASE/"build"
        if legacy_encounters:
            folder /= "legacy_encounters"
        if roundoff != "legacy":
            folder /= f"roundoff_{roundoff}"
        self.dll = ct.CDLL(str(folder/"orbit.dll"))
        flags = self.dll.orbit_flags() if hasattr(self.dll,"orbit_flags") else -1
        expected = int(roundoff=="compensated") | (int(not legacy_encounters)<<1)
        if flags == -1 or (flags & 3) != expected:
            raise RuntimeError(f"Stale orbit.dll in {folder}. Rebuild with experiments/build.py "
                               f"--roundoff {roundoff}" + (" --legacy-encounters" if legacy_encounters else ""))
        self.roundoff = roundoff
        self.legacy_encounters = legacy_encounters
        self.epoch = case["epoch"]
        self.nominal = case["nominal"]
        self.factor = case["factor"]
        self.mu = np.ascontiguousarray(eph.mu)
        self.times = mesh(self.epoch, jd(2036,4,14)+100, scale)
        self.nstep = len(self.times)-1
        self.window = np.full(self.nstep,-1,dtype=np.int32)
        mid = (self.times[1:]+self.times[:-1])/2
        for i,year in enumerate((2029,2036)):
            self.window[abs(mid-jd(year,4,14))<=100] = i
        p,v = eph.at(self.times)
        self.earth = np.ascontiguousarray(np.column_stack((p[:,3],v[:,3])))
        self.sun = np.r_[p[0,0],v[0,0]]
        self.stages = np.empty((self.nstep,12,33))
        for i in range(12):
            p,v=eph.at(self.times[:-1]+C[i]*np.diff(self.times))
            self.stages[:,i,:30]=p.reshape(-1,30)
            self.stages[:,i,30:]=v[:,0]
        self.dll.last_error.restype=ct.c_char_p
        self.dll.set_grid.argtypes=[ct.c_int]+[PTR]*5
        self.dll.run_gpu.argtypes=[PTR,ct.c_int]
        self.dll.run_cpu.argtypes=[PTR,ct.c_int,ct.c_int]+[PTR]*5
        self.dll.run_cpu.restype=None
        self.args = tuple(x.ctypes.data for x in (self.times,self.stages,self.earth,self.mu,self.window))
        self.prep_seconds=perf_counter()-start

    def activate(self):
        if self.dll.set_grid(self.nstep,*self.args):
            raise RuntimeError(self.dll.last_error().decode())

    def run(self,z,backend="gpu"):
        z=np.atleast_2d(z)
        tracks=np.zeros((len(z),16))
        tracks[:,:6]=elements_to_state(self.nominal+z@self.factor.T,self.sun,self.mu[0])
        tracks[:,6]=tracks[:,11]=1e80
        if backend=="gpu":
            if self.dll.run_gpu(tracks.ctypes.data,len(z)):
                raise RuntimeError(self.dll.last_error().decode())
        elif backend=="cpu":
            self.dll.run_cpu(tracks.ctypes.data,len(z),self.nstep,*self.args)
        else:
            raise ValueError(backend)
        if not np.all(np.isfinite(tracks)) or np.any(tracks[:,[6,11]]>=1e79):
            raise ArithmeticError("invalid or absent encounter")
        return tracks

