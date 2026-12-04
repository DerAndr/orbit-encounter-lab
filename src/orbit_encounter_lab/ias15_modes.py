"""Run nominal IAS15 controller comparisons."""
from decimal import Decimal
import json
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

from .model_paths import AU, DATA, PLANETS, SRC, EROS, EROS_CAD
from .case_inputs import ORIGIN, published, start_state
from .apophis_forces_native import apply_gate
from .assist_reference import ASTEROIDS, state
from .modern_sbdb import Solution
from .modern_sbdb_assist import JointReference

FLOOR=.0005


def model_for(body,solution,origin,mode,epsilon,floor=FLOOR):
    m=JointReference(solution,adaptive_mode=mode,epsilon=epsilon,min_dt=floor,
                     jd_origin=origin,planets=PLANETS)
    if body=="Apophis":
        m.forces.remove("SUN_HARMONICS")
        apply_gate(m,pole_of_date=True)
    return m


def inputs(body):
    source=SRC if body=="Apophis" else EROS
    sol=Solution.from_file(source)
    if body=="Apophis":
        rows=published()
        origin=ORIGIN
        known=json.loads((DATA/"apophis_mission_events.json").read_bytes())["events"]
        independent={(r["date"],r["body"]):r for r in known}
        checkpoints=([sol.epoch+i for i in [1,7,30,90,180]]+[2461200.5]
                     +[sol.epoch+y*365.25 for y in range(1,16)])
    else:
        raw=json.loads(EROS_CAD.read_bytes())
        rows=[{**dict(zip(raw["fields"],v)),"body":"Earth"} for v in raw["data"] if "2012-Jan" in v[3]]
        known=json.loads((DATA/"eros_benchmarks.json").read_bytes())["horizons"]["five_minute_grid"]
        independent={(rows[0]["cd"],"Earth"):{"km":known["km"],"minus_CAD_s":known["time_minus_cad_s"]}}
        origin=round(float(rows[0]["jd"])-.5)+.5
        checkpoints=[]
    m=model_for(body,sol,origin,"global",1e-10)
    if body=="Apophis":
        _,y,_=start_state(sol,m)
    else:
        p=m.ephem.get_particle("Sun",sol.epoch-origin)
        y=sol.heliocentric(sol.mean,p.m,tp_offset_days=0.)+state(p)
        archive=json.loads((DATA/"eros_benchmarks.json").read_bytes())["default_pair"]
        np.testing.assert_allclose(y, archive["rows"][0]["initial_ssb_icrf_au_aud"], rtol=0, atol=8e-16)
    return sol,y,rows,origin,checkpoints,independent


def step_monitor(sim,origin,floor):
    seen={"last":0,"max_step_number_gap":0,"min_accepted_days":None,"at_floor":0,"below_floor":0,
          "first_floor_jd":None,"last_floor_jd":None}
    def heartbeat(ptr):
        s=ptr.contents
        if s.steps_done<=seen["last"] or not s.dt_last_done:
            return
        seen["max_step_number_gap"]=max(seen["max_step_number_gap"],s.steps_done-seen["last"])
        seen["last"]=s.steps_done
        dt=abs(s.dt_last_done)
        seen["min_accepted_days"]=dt if seen["min_accepted_days"] is None else min(dt,seen["min_accepted_days"])
        if abs(dt-floor)<=1e-13:
            seen["at_floor"]+=1
            if seen["first_floor_jd"] is None: seen["first_floor_jd"]=origin+s.t
            seen["last_floor_jd"]=origin+s.t
        elif dt<floor:
            seen["below_floor"]+=1
    sim.heartbeat=heartbeat
    return seen


def minimum(center,grid,rv):
    def hermite(stride):
        x=grid[::stride]-center
        spline=CubicHermiteSpline(x,rv[::stride,:3],rv[::stride,3:])
        def g(t): return spline(t)@spline(t,1)
        if not g(x[0])<0<g(x[-1]):
            raise ValueError("No interior minimum in the archived bracket")
        dt=brentq(g,x[0],x[-1],xtol=2e-15)
        return float(np.linalg.norm(spline(dt))*AU),dt*86400
    km,sec=hermite(1)
    coarse,coarse_s=hermite(2)
    return km,sec,coarse-km,coarse_s-sec


def run(body,init,mode,epsilon,origin,output_mode,floor=FLOOR):
    sol,y,rows,_,checkpoints,independent=init
    m=model_for(body,sol,origin,mode,epsilon,floor)
    s,ex=m.setup(sol.epoch-origin,y)
    assert s.ri_ias15.adaptive_mode.lower()==mode and s.ri_ias15.epsilon==epsilon
    assert s.ri_ias15.min_dt==floor and ex.gr_eih_sources==11
    monitor=step_monitor(s,origin,floor)
    grids=[float(row["jd"])+np.arange(-1200,1201,30)/86400 for row in rows]
    points=sorted(set(checkpoints+[float(r["jd"]) for r in rows]+[v for grid in grids for v in grid]))
    states={}
    tic=perf_counter()
    for jd in points:
        if output_mode=="dense":
            ex.integrate_or_interpolate(jd-origin)
        else:
            s.integrate(jd-origin,exact_finish_time=1)
        states[jd]=state(s.particles[0])
    wall=perf_counter()-tic
    assert s.steps_done==monitor["last"] and monitor["max_step_number_gap"]==1 and s.ri_ias15.adaptive_mode.lower()==mode
    events=[]
    for row,grid in zip(rows,grids):
        center=float(row["jd"])
        rv=np.array([states[t]-state(m.ephem.get_particle(row["body"],t-origin)) for t in grid])
        km,offset,coarse_km,coarse_s=minimum(center,grid,rv)
        correction=float(Decimal.from_float(center)-Decimal(row["jd"]))*86400
        other=independent[row["cd"],row["body"]]
        events.append({"date":row["cd"],"body":row["body"],"km":km,"minus_CAD_km":km-float(row["dist"])*AU,
            "minus_published_JD_s":offset+correction,"minus_binary64_CAD_center_s":offset,
            "minus_reference_km":km-other["km"],"minus_reference_s":
            (offset-other["minus_CAD_s"]) if body=="Apophis" else offset+correction-other["minus_CAD_s"],
            "coarsen_km":coarse_km,"coarsen_s":coarse_s})
    result=dict(body=body,requested=mode,effective=s.ri_ias15.adaptive_mode,epsilon=epsilon,
                floor_days=floor,origin=origin,sample=output_mode,n_requested_times=len(points),
                n_accepted=int(s.steps_done),monitor=monitor,propagation_seconds=wall,events=events)
    return result
