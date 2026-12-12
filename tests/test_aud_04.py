"""Lightweight tests for the audited station-frame and two-way conventions."""
import math
import unittest

import numpy as np

from studies.wave2.od import joint_od_turnover as study

try:
    import erfa
except ImportError:
    erfa = None


class StationRotationTests(unittest.TestCase):
    def test_production_rotation_is_orthogonal(self):
        matrix = study.itrs_to_gcrs_matrix(2455000.4992456, 2455000.5)
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), rtol=0.0, atol=2e-15)
        vector = np.array([0.3, -0.4, 0.5])
        self.assertAlmostEqual(float(np.linalg.norm(matrix @ vector)), float(np.linalg.norm(vector)), places=14)

    @unittest.skipIf(erfa is None, "pyerfa is optional for the public test suite")
    def test_matched_rotation_uses_erfa_gcrs_to_itrs_transpose(self):
        jd_utc = 2455000.4992456
        utc1, utc2 = 2451545.0, jd_utc - 2451545.0
        tai1, tai2 = erfa.utctai(utc1, utc2)
        tt1, tt2 = erfa.taitt(tai1, tai2)
        jd_tt = tt1 + tt2
        production_itrs_to_gcrs = study.itrs_to_gcrs_matrix(jd_utc, jd_tt)
        erfa_gcrs_to_itrs = erfa.c2t06a(tt1, tt2, utc1, utc2, 0.0, 0.0)
        site = np.array([study.RE / study.AU, 0.0, 0.0])
        displacement_m = np.linalg.norm((erfa_gcrs_to_itrs.T - production_itrs_to_gcrs) @ site) * study.AU * 1000.0
        self.assertLess(float(displacement_m), 1.0)


class TwoWaySignConventionTests(unittest.TestCase):
    def test_centered_two_way_range_rate_for_moving_station(self):
        c_km_s = 299792.458
        station_speed_km_s = 0.02
        target_x_km = 40000000.0

        def two_way_range(receive_seconds):
            station_receive = station_speed_km_s * receive_seconds
            tau_down = (target_x_km - station_receive) / c_km_s
            bounce_time = receive_seconds - tau_down
            transmit_time = (bounce_time - target_x_km / c_km_s) / (1.0 - station_speed_km_s / c_km_s)
            tau_up = bounce_time - transmit_time
            return c_km_s * (tau_down + tau_up) / 2.0

        exact = -station_speed_km_s / (1.0 - station_speed_km_s / c_km_s)
        rates = []
        for step in (8.0, 4.0, 2.0, 1.0):
            rates.append((two_way_range(step) - two_way_range(-step)) / (2.0 * step))
        rounding_bound = math.ulp(target_x_km) * (1.0 / 1.0 + 1.0 / 2.0)
        self.assertLessEqual(abs(rates[-1] - exact), rounding_bound)
        self.assertLessEqual(abs(rates[-1] - rates[-2]), 2.0 * rounding_bound)


if __name__ == "__main__":
    unittest.main()
