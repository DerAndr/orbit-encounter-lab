"""Use the SBDB Marsden acceleration in ASSIST, retaining correlated clone coefficients."""
import numpy as np

from .assist_reference import Reference


class JointReference(Reference):
    def __init__(self, solution, **kwargs):
        super().__init__(**kwargs)
        self.solution = solution
        self.select(solution.mean)

    def select(self, row):
        if self.solution.parameter(row,"DT") != 0:
            raise ValueError("A time-lagged g(r) needs a distinct physical implementation")
        self.amplitudes = self.solution.nongrav(row)

    def setup(self,t,y):
        sim, extra = super().setup(t,y)
        if any(self.amplitudes):
            extra.forces = self.forces + ["NON_GRAVITATIONAL"]
            extra.particle_params = np.array(self.amplitudes,dtype=np.float64)
            for key,value in self.solution.law.items():
                setattr(extra,key,value)
        return sim,extra
