"""Read complete JPL SBDB covariance-epoch solutions and their joint orbit/force draws."""
import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ELEMENT = {"e":"e", "q":"q", "tp":"tp", "node":"om", "peri":"w", "i":"i"}
UNITS = {"e":None, "q":"au", "tp":"TDB", "node":"deg", "peri":"deg", "i":"deg"}
ACCELS = ("A1","A2","A3")
J2000_OBLIQUITY = math.radians(84381.448/3600)


class Solution:
    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def __init__(self, snapshot, *, allow_nominal_only=False):
        self.object = snapshot["object"]
        orbit = snapshot["orbit"]
        self.id = str(orbit["orbit_id"])
        if orbit["equinox"] != "J2000":
            raise ValueError(f"Unsupported orbit equinox {orbit['equinox']}")
        cov = orbit.get("covariance")
        if cov is None and not allow_nominal_only:
            raise ValueError("This calculation requires a published covariance")
        epoch = orbit["epoch"] if cov is None else cov["epoch"]
        self.epoch = float(epoch)
        self._cov_epoch = self.epoch
        self.pars = {p["name"]:p for p in orbit.get("model_pars",[])}
        self.labels = (tuple(ELEMENT) + tuple(k for k in ACCELS if k in self.pars)
                       if cov is None else tuple(cov["labels"]))
        if cov is not None and "elements" in cov:
            elements = cov["elements"]
        elif float(orbit["epoch"]) == self.epoch:
            elements = orbit["elements"]
        else:
            raise ValueError("Missing osculating elements at the covariance epoch")
        by_name = {v["name"]:v for v in elements}
        self.nominal_dt_days = float(Decimal(str(epoch))-Decimal(str(by_name["tp"]["value"])))
        self.index = {k:i for i,k in enumerate(self.labels)}
        if len(self.index)!=len(self.labels) or not set(ELEMENT).issubset(self.index):
            raise ValueError("Invalid SBDB covariance labels")
        for key,label in ELEMENT.items():
            if by_name[label]["units"] != UNITS[key]:
                raise ValueError(f"Unsupported element units for {label}")
        if set(self.labels)-set(ELEMENT)-set(ACCELS)-{"DT"}:
            raise ValueError(f"Unsupported fitted parameters in {self.labels}")
        for key in ACCELS:
            if key in self.pars and self.pars[key]["units"] not in ("au/d^2","au/day^2"):
                raise ValueError(f"Unsupported {key} units")
            if key in self.pars and self.pars[key]["kind"] == "EST" and key not in self.index:
                raise ValueError(f"Fitted {key} missing from joint covariance")
        if "DT" in self.pars and self.pars["DT"]["units"] not in ("d","day","days"):
            raise ValueError("Unsupported DT (time lag) units")
        self.mean = np.array([float((by_name[ELEMENT[k]] if k in ELEMENT else self.pars[k])["value"])
                              for k in self.labels])
        self.law = {alias:float(self.pars.get(k,{"value":default})["value"])
                    for alias,k,default in (("alpha","ALN",.1112620426),("nk","NK",4.6142),
                      ("nm","NM",2.15),("nn","NN",5.093),("r0","R0",2.808))}
        if cov is None:
            self.cov = self.factor = self.scales = None
            return
        self.cov = np.asarray(cov["data"],dtype=np.float64)
        if self.cov.shape != (len(self.labels),len(self.labels)) or not np.isfinite(self.cov).all():
            raise ValueError("Invalid covariance size or nonfinite entry")
        self.scales = np.sqrt(np.diag(self.cov))
        if not np.all(self.scales>0):
            raise ValueError("Covariance variances must be positive")
        corr = self.cov / np.outer(self.scales,self.scales)
        np.testing.assert_allclose(corr,corr.T,rtol=0,atol=2e-13)
        self.factor = self.scales[:,None]*np.linalg.cholesky(corr)
        np.testing.assert_allclose(self.factor@self.factor.T/np.outer(self.scales,self.scales),
                                   corr,rtol=0,atol=2e-13)

    def draw(self,n,seed):
        return self.mean + self.draw_offsets(n,seed)

    def draw_offsets(self,n,seed):
        """Joint perturbations in native units, retaining sub-ULP shifts of the absolute TP."""
        if self.factor is None:
            if n:
                raise ValueError("Sampling requires a published covariance")
            return np.empty((0,len(self.labels)))
        return np.random.default_rng(seed).standard_normal((n,len(self.labels))) @ self.factor.T

    def parameter(self, row, name):
        if name in self.index:
            return float(row[self.index[name]])
        return float(self.pars.get(name,{"value":0.0})["value"])

    def nongrav(self,row):
        return tuple(self.parameter(row,k) for k in ACCELS)

    def heliocentric(self,row,mu_sun,*,tp_offset_days=None):
        """Geometric equatorial J2000 state at covariance epoch, AU and AU/TDB day.

        Universal Kepler equation from perihelion. Handles elliptic, parabolic and
        hyperbolic motion without dividing by 1-e when computing the Cartesian state.
        """
        e,q,tp,om,w,inc = (float(row[self.index[k]]) for k in ELEMENT)
        if e < 0 or q <= 0 or mu_sun<=0:
            raise ValueError("Unphysical conic")
        if tp_offset_days is None:
            tp_offset_days = tp-self.mean[self.index["tp"]]
        dt = (self.epoch-self._cov_epoch)+self.nominal_dt_days-float(tp_offset_days)
        alpha = (1-e)/q
        mu_sqrt = math.sqrt(mu_sun)
        if alpha>0:
            dt = math.remainder(dt, 2*math.pi/(mu_sqrt*alpha**1.5))
        def cs(x):
            z = alpha*x*x
            if abs(z)<1e-4:
                return .5+z*(-1/24+z*(1/720-z/40320)), 1/6+z*(-1/120+z*(1/5040-z/362880))
            u = math.sqrt(abs(z))
            if z>0:
                return 2*math.sin(u/2)**2/z, (u-math.sin(u))/u**3
            return 2*math.sinh(u/2)**2/(-z), (math.sinh(u)-u)/u**3
        target = mu_sqrt*abs(dt)
        if target:
            def equation(x):
                return q*x+e*x**3*cs(x)[1]-target
            hi = min(target/q,1.)
            while equation(hi)<0:
                hi *= 2
            x = math.copysign(brentq(equation,0.,hi,xtol=5e-16),dt)
        else:
            x = 0.
        c,s = cs(x)
        x2c = x*x*c
        vperi = math.sqrt(mu_sun*(1+e)/q)
        k = x*(1-alpha*x*x*s)
        radius = q+e*x2c
        perifocal = np.array([[q-x2c, q*k*vperi/mu_sqrt],
                              [-mu_sqrt*k/radius, (1-x2c/radius)*vperi]])
        om,w,inc = np.radians([om,w,inc])
        co,so,cw,sw,ci,si = np.cos(om),np.sin(om),np.cos(w),np.sin(w),np.cos(inc),np.sin(inc)
        axes = np.array([[co*cw-so*sw*ci, so*cw+co*sw*ci, sw*si],
                         [-co*sw-so*cw*ci,-so*sw+co*cw*ci,cw*si]])
        xyz = perifocal @ axes
        ce,se = math.cos(J2000_OBLIQUITY),math.sin(J2000_OBLIQUITY)
        yy,zz = xyz[:,1].copy(),xyz[:,2].copy()
        xyz[:,1],xyz[:,2] = ce*yy-se*zz, se*yy+ce*zz
        return xyz.reshape(6)
