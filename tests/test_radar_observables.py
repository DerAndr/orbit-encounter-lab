"""Independent tests for the moving-endpoint two-way radar observable."""
import math
import unittest

import numpy as np

from studies.wave2.od.two_way_radar import RadarConvergenceError, solve_two_way_radar


C = 299_792.458


def linear_state(origin, velocity):
    origin = np.asarray(origin, dtype=float)
    velocity = np.asarray(velocity, dtype=float)

    def state(t):
        return origin + velocity * float(t), velocity.copy()

    return state


def constant_state(position):
    return linear_state(position, (0.0, 0.0, 0.0))


def independent_rate(result, c=C):
    x_b, v_b = result.target_at_reflection
    s_e, v_e = result.station_at_emission
    s_r, v_r = result.station_at_reception
    nd = (x_b - s_r) / np.linalg.norm(x_b - s_r)
    nu = (x_b - s_e) / np.linalg.norm(x_b - s_e)
    db_dr = (1 + np.dot(nd, v_r) / c) / (1 + np.dot(nd, v_b) / c)
    de_dr = db_dr * (1 - np.dot(nu, v_b) / c) / (1 - np.dot(nu, v_e) / c)
    return c * (1 - de_dr) / 2


def independent_residuals(result, target, station, c=C):
    x_b, _ = target(result.reflection_s)
    s_r, _ = station(result.receive_s)
    s_e, _ = station(result.emission_s)
    down = result.receive_s - result.reflection_s - np.linalg.norm(x_b - s_r) / c
    up = result.reflection_s - result.emission_s - np.linalg.norm(x_b - s_e) / c
    return float(down), float(up)


class TwoWayRadarObservableTests(unittest.TestCase):
    def solve(self, receive_s, target, station, **kwargs):
        result = solve_two_way_radar(receive_s, target, station, C, **kwargs)
        self.assertTrue(result.converged)
        self.assertLess(result.emission_s, result.reflection_s)
        self.assertLess(result.reflection_s, result.receive_s)
        down, up = independent_residuals(result, target, station)
        self.assertLessEqual(abs(down), 1e-6)
        self.assertLessEqual(abs(up), 1e-6)
        self.assertAlmostEqual(result.downlink_residual_s, down, delta=1e-9)
        self.assertAlmostEqual(result.uplink_residual_s, up, delta=1e-9)
        self.assertAlmostEqual(result.range_km, C * (receive_s - result.emission_s) / 2, delta=1e-9)
        self.assertAlmostEqual(result.range_rate_km_s, independent_rate(result), delta=3e-11)
        return result

    def test_stationary_endpoint_factor_of_two_and_event_residuals(self):
        distance = 42_000_000.0
        target = constant_state((distance, 0, 0))
        station = constant_state((0, 0, 0))
        result = self.solve(0.0, target, station)
        self.assertTrue(result.converged)
        self.assertEqual(result.receive_s, 0.0)
        self.assertLess(result.emission_s, result.reflection_s)
        self.assertLess(result.reflection_s, result.receive_s)
        self.assertAlmostEqual(result.range_km, distance, places=7)
        self.assertAlmostEqual(result.range_rate_km_s, 0.0, places=12)
        self.assertEqual(result.downlink_iterations > 0, True)
        self.assertEqual(result.uplink_iterations > 0, True)
        self.assertLess(max(map(abs, independent_residuals(result, target, station))), 1e-9)

    def test_receding_and_approaching_target_have_correct_signed_rate(self):
        distance, speed = 42_000_000.0, 12.0
        station = constant_state((0, 0, 0))
        for signed_speed in (speed, -speed):
            target = linear_state((distance, 0, 0), (signed_speed, 0, 0))
            result = self.solve(0.0, target, station)
            self.assertAlmostEqual(result.range_km, distance * C / (C + signed_speed), delta=2e-6)
            self.assertAlmostEqual(result.range_rate_km_s, signed_speed / (1 + signed_speed / C), delta=1e-10)
            self.assertAlmostEqual(result.range_rate_km_s, independent_rate(result), delta=3e-11)

    def test_moving_transmitter_and_receiver_uses_two_distinct_station_events(self):
        distance, speed = 10_000_000.0, 25.0
        target = constant_state((distance, 0, 0))
        station = linear_state((0, 0, 0), (speed, 0, 0))
        result = self.solve(0.0, target, station)
        expected_rate = -speed / (1 - speed / C)
        expected_range = distance * C / (C - speed)
        self.assertAlmostEqual(result.range_km, expected_range, delta=2e-6)
        self.assertAlmostEqual(result.range_rate_km_s, expected_rate, delta=1e-10)
        s_e, _ = result.station_at_emission
        s_r, _ = result.station_at_reception
        self.assertGreater(float(np.linalg.norm(s_e - s_r)), 0.0)
        self.assertAlmostEqual(result.range_rate_km_s, independent_rate(result), delta=3e-11)

    def test_receive_epoch_translation_and_seconds_units(self):
        distance, speed, epoch = 12_000_000.0, 4.0, 86_400.0
        target = linear_state((distance - speed * epoch, 0, 0), (speed, 0, 0))
        station = constant_state((0, 0, 0))
        result = self.solve(epoch, target, station)
        self.assertAlmostEqual(result.range_km, distance * C / (C + speed), delta=2e-6)
        self.assertAlmostEqual(result.range_rate_km_s, speed / (1 + speed / C), delta=1e-10)
        self.assertLess(abs(result.receive_s - epoch), 1e-12)

    def test_derivative_matches_symmetric_receive_time_difference(self):
        distance, speed = 30_000_000.0, -8.0
        target = linear_state((distance, 0, 0), (speed, 0, 0))
        station = linear_state((0, 0, 0), (0.2, 0, 0))
        result = self.solve(0.0, target, station)
        step = 0.25
        plus = self.solve(step, target, station)
        minus = self.solve(-step, target, station)
        fd_rate = (plus.range_km - minus.range_km) / (2 * step)
        self.assertAlmostEqual(result.range_rate_km_s, fd_rate, delta=1e-7)
        self.assertAlmostEqual(result.range_rate_km_s, independent_rate(result), delta=3e-11)

    def test_malformed_nonfinite_and_nonphysical_inputs_fail(self):
        station = constant_state((0, 0, 0))
        for target in (
            lambda t: (np.array((1.0, 2.0)), np.zeros(3)),
            lambda t: (np.array((np.nan, 0.0, 0.0)), np.zeros(3)),
            lambda t: (np.array((1e6, 0.0, 0.0)), np.array((C, 0.0, 0.0))),
            lambda t: (_ for _ in ()).throw(KeyError("missing target epoch")),
        ):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    self.solve(0.0, target, station)
        with self.assertRaises(ValueError):
            solve_two_way_radar(0.0, constant_state((1, 0, 0)), station, 0.0)

    def test_coincident_endpoints_and_nonconvergence_are_not_successes(self):
        station = constant_state((0, 0, 0))
        with self.assertRaises(ValueError):
            self.solve(0.0, constant_state((0, 0, 0)), station)
        target = linear_state((1e9, 0, 0), (1e5, 0, 0))
        with self.assertRaises(RadarConvergenceError):
            self.solve(0.0, target, station, tolerance_s=1e-15, max_iterations=1)

    def test_each_endpoint_query_is_covered_and_missing_events_fail(self):
        target = constant_state((10_000_000.0, 0, 0))
        station = linear_state((0, 0, 0), (0.1, 0, 0))
        probe = self.solve(0.0, target, station)
        b, e, r = probe.reflection_s, probe.emission_s, probe.receive_s

        def bounded(base, lower=-math.inf, upper=math.inf):
            def state(t):
                if t < lower or t > upper:
                    raise KeyError(f"outside modeled interval: {t}")
                return base(t)
            return state

        # Querying any required event outside its source interval must fail.
        cases = (
            (bounded(target, lower=r + 1e-6), station),       # target at reception
            (bounded(target, lower=b + 1e-6), station),       # target at reflection
            (target, bounded(station, lower=e + 1e-6)),       # station at emission
            (target, bounded(station, upper=r - 1e-6)),       # station at reception
        )
        for providers in cases:
            with self.subTest(bounds=providers):
                with self.assertRaises(ValueError):
                    self.solve(r, *providers)

    def test_provider_reusing_mutable_state_buffers_is_safe(self):
        c_km_s = C
        target_origin = np.array((25_000_000.0, 0.0, 0.0))
        target_velocity = np.array((7.0, 0.0, 0.0))
        target_position_buffer = np.zeros(3)
        target_velocity_buffer = target_velocity.copy()
        station_origin = np.zeros(3)
        station_velocity = np.array((0.3, -0.1, 0.0))
        station_position_buffer = np.zeros(3)
        station_velocity_buffer = station_velocity.copy()

        def target_at(t):
            target_position_buffer[:] = target_origin + target_velocity * t
            return target_position_buffer, target_velocity_buffer

        def station_at(t):
            station_position_buffer[:] = station_origin + station_velocity * t
            return station_position_buffer, station_velocity_buffer

        result = solve_two_way_radar(0.0, target_at, station_at, c_km_s)
        expected_xb = target_origin + target_velocity * result.reflection_s
        expected_se = station_origin + station_velocity * result.emission_s
        expected_sr = station_origin
        np.testing.assert_allclose(result.target_at_reflection[0], expected_xb, rtol=0, atol=1e-9)
        np.testing.assert_allclose(result.station_at_emission[0], expected_se, rtol=0, atol=1e-9)
        np.testing.assert_allclose(result.station_at_reception[0], expected_sr, rtol=0, atol=1e-9)
        self.assertAlmostEqual(result.range_rate_km_s, independent_rate(result), delta=3e-11)
    def test_stationary_target_with_nonzero_reception_epoch(self):
        target = constant_state((6_000_000.0, 0, 0))
        station = constant_state((0, 0, 0))
        result = self.solve(86400.0, target, station)
        self.assertAlmostEqual(result.range_km, 6_000_000.0, delta=1e-6)
        self.assertAlmostEqual(result.range_rate_km_s, 0.0, delta=3e-11)


if __name__ == "__main__":
    unittest.main()
