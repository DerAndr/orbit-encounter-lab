"""Independent analytic kernel checks for the public two-way radar solver."""
import unittest

import numpy as np

from studies.wave2.od.two_way_radar import RadarConvergenceError, solve_two_way_radar


C = 299792.458


def linear_state(position, velocity):
    p0 = np.asarray(position, dtype=float)
    v = np.asarray(velocity, dtype=float)

    def at(time_s):
        return p0 + v * time_s, v.copy()

    return at


class TwoWayRadarKernelTests(unittest.TestCase):
    def test_stationary_endpoints_range_and_rate(self):
        distance = 123456.0
        result = solve_two_way_radar(0.0, linear_state([distance, 0, 0], [0, 0, 0]),
                                     linear_state([0, 0, 0], [0, 0, 0]), C)
        self.assertAlmostEqual(result.range_km, distance, places=9)
        self.assertAlmostEqual(result.range_rate_km_s, 0.0, places=13)
        self.assertTrue(result.converged)
        self.assertLess(result.emission_s, result.reflection_s)
        self.assertLess(result.reflection_s, result.receive_s)
        self.assertLessEqual(abs(result.downlink_residual_s), 1.0e-10)
        self.assertLessEqual(abs(result.uplink_residual_s), 1.0e-10)

    def test_radial_recession_and_approach(self):
        distance, speed = 5.0e6, 12.0
        for signed_speed in (speed, -speed):
            target = linear_state([distance, 0, 0], [signed_speed, 0, 0])
            result = solve_two_way_radar(0.0, target, linear_state([0, 0, 0], [0, 0, 0]), C)
            self.assertAlmostEqual(result.range_km, C * distance / (C + signed_speed), places=7)
            self.assertAlmostEqual(result.range_rate_km_s, signed_speed / (1 + signed_speed / C), places=10)

    def test_moving_transmitter(self):
        distance, speed = 3.0e6, 25.0
        target = linear_state([distance, 0, 0], [0, 0, 0])
        station = linear_state([0, 0, 0], [speed, 0, 0])
        result = solve_two_way_radar(0.0, target, station, C)
        self.assertAlmostEqual(result.range_km, distance / (1 - speed / C), places=7)
        self.assertAlmostEqual(result.range_rate_km_s, -speed / (1 - speed / C), places=10)

    def test_saved_endpoints_reconstruct_legs_and_half_sum(self):
        target = linear_state([8.0e6, 0, 0], [4.0, 1.0, 0.0])
        station = linear_state([0.0, 0, 0], [2.0, -0.5, 0.0])
        result = solve_two_way_radar(86400.0, target, station, C)
        x_b, _ = result.target_at_reflection
        s_r, _ = result.station_at_reception
        s_e, _ = result.station_at_emission
        down = np.linalg.norm(x_b - s_r)
        up = np.linalg.norm(x_b - s_e)
        self.assertAlmostEqual(result.downlink_residual_s,
                               (result.receive_s - result.reflection_s) - down / C, places=13)
        self.assertAlmostEqual(result.uplink_residual_s,
                               (result.reflection_s - result.emission_s) - up / C, places=13)
        self.assertLess(abs(result.range_km - (down + up) / 2.0), 1.0e-5)

    def test_time_is_seconds_relative_to_origin(self):
        distance, speed = 2.0e6, 3.0
        target = linear_state([distance, 0, 0], [speed, 0, 0])
        station = linear_state([0, 0, 0], [0, 0, 0])
        result = solve_two_way_radar(86400.0, target, station, C)
        expected = C * (distance + speed * 86400.0) / (C + speed)
        self.assertLess(abs(result.range_km - expected), 1.0e-5)

    def test_implicit_rate_matches_centered_range_derivative(self):
        target = linear_state([8.0e6, 1.0e6, -2.0e5], [4.0, 2.0, -0.5])
        station = linear_state([0.0, 0.0, 0.0], [1.0, -0.25, 0.1])
        result = solve_two_way_radar(0.0, target, station, C)
        rates = []
        for half_step in (128.0, 64.0, 32.0):
            plus = solve_two_way_radar(half_step, target, station, C)
            minus = solve_two_way_radar(-half_step, target, station, C)
            rates.append((plus.range_km - minus.range_km) / (2.0 * half_step))
        self.assertLess(abs(rates[-1] - result.range_rate_km_s), 1.0e-7)
        self.assertLess(abs(rates[-1] - rates[-2]), 1.0e-7)

    def test_reused_callback_buffers_preserve_all_saved_endpoints(self):
        target = linear_state([1.0e6, 0.0, 0.0], [0.0, 0.0, 0.0])
        position = np.zeros(3)
        velocity = np.array([30.0, 0.0, 0.0])

        def moving_station(time_s):
            position[0] = velocity[0] * time_s
            return position, velocity

        result = solve_two_way_radar(0.0, target, moving_station, C)
        self.assertEqual(result.station_at_reception[0][0], 0.0)
        s_r, _ = result.station_at_reception
        x_b, _ = result.target_at_reflection
        s_e, _ = result.station_at_emission
        down = np.linalg.norm(x_b - s_r)
        up = np.linalg.norm(x_b - s_e)
        down_residual = (result.receive_s - result.reflection_s) - down / C
        up_residual = (result.reflection_s - result.emission_s) - up / C
        self.assertLessEqual(abs(down_residual), 1.0e-10)
        self.assertLessEqual(abs(up_residual), 1.0e-10)
    def test_callback_coverage_error_is_not_silently_ignored(self):
        def limited_target(time_s):
            if time_s < -1.0:
                raise LookupError("outside state coverage")
            return np.array([1.0e6, 0.0, 0.0]), np.zeros(3)

        with self.assertRaises(ValueError):
            solve_two_way_radar(0.0, limited_target,
                                linear_state([0, 0, 0], [0, 0, 0]), C)
    def test_forced_nonconvergence_is_explicit(self):
        with self.assertRaises(RadarConvergenceError):
            solve_two_way_radar(0.0, linear_state([1.0e7, 0, 0], [100.0, 0, 0]),
                                linear_state([0, 0, 0], [0, 0, 0]), C,
                                tolerance_s=1.0e-14, max_iterations=1)

    def test_invalid_inputs_and_singular_endpoints_fail(self):
        with self.assertRaises(ValueError):
            solve_two_way_radar(float("nan"), linear_state([1, 0, 0], [0, 0, 0]),
                                linear_state([0, 0, 0], [0, 0, 0]), C)
        with self.assertRaises(ValueError):
            solve_two_way_radar(0.0, lambda _t: ([1, 2], [0, 0, 0]),
                                linear_state([0, 0, 0], [0, 0, 0]), C)
        with self.assertRaises(ValueError):
            solve_two_way_radar(0.0, linear_state([0, 0, 0], [0, 0, 0]),
                                linear_state([0, 0, 0], [0, 0, 0]), C)


if __name__ == "__main__":
    unittest.main()
