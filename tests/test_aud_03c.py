import unittest

import numpy as np

from orbit_encounter_lab.everhart27_isolation import isolate_step


def _fixture(position):
    coefficients = np.zeros((len(position), 6))
    coefficients[:, 0] = position
    coefficients[:-1, 3] = np.arange(1, len(position)) * position[1:]
    return coefficients


def _isolate(coefficients, *, initially_owns_left=True, pieces=None):
    def asteroid_at(u):
        return np.polynomial.polynomial.polyval(u, coefficients)

    if pieces is None:
        pieces = [(0., 1., np.zeros((1, 6)))]
    return isolate_step(
        asteroid_at, lambda u: np.zeros(6), 1.,
        initially_owns_left=initially_owns_left,
        asteroid_coefficients=coefficients, earth_pieces=pieces)


class InteriorMinimumRegression(unittest.TestCase):
    def test_left_endpoint_zero_does_not_hide_interior_minimum(self):
        result = _isolate(_fixture([1., 0., -.75, 1.]))
        interior = [event for event in result.candidates
                    if 0. < event.fraction < 1.]
        self.assertEqual(len(interior), 1, result)
        self.assertAlmostEqual(interior[0].fraction, .5, places=14)
        self.assertEqual(interior[0].direction, "minimum")
        self.assertEqual(sum(event.fraction == 0. for event in result.candidates), 1)
        self.assertFalse(result.unresolved, result.unresolved)

    def test_right_endpoint_zero_does_not_hide_interior_minimum(self):
        result = _isolate(_fixture([1.25, -1.5, 2.25, -1.]))
        interior = [event for event in result.candidates
                    if 0. < event.fraction < 1.]
        self.assertEqual(len(interior), 1, result)
        self.assertAlmostEqual(interior[0].fraction, .5, places=14)
        self.assertEqual(interior[0].direction, "minimum")
        self.assertEqual(sum(event.fraction == 1. for event in result.candidates), 1)
        self.assertFalse(result.unresolved, result.unresolved)

    def test_repeated_root_remains_explicitly_unresolved(self):
        # x=1+(t-.5)^3 has a repeated radial root at t=.5 with no crossing.
        result = _isolate(_fixture([.875, .75, -1.5, 1.]))
        self.assertFalse(result.candidates, result.candidates)
        self.assertTrue(result.unresolved, result)

    def test_interior_root_near_ephemeris_knot_is_not_duplicated(self):
        coefficients = _fixture([1., 0., -.75, 1.])
        # A knot at 0.5001 leaves the simple minimum just inside the left
        # ephemeris segment and the endpoint root at the global left edge.
        pieces = [(0., .5001, np.zeros((1, 6))),
                  (.5001, 1., np.zeros((1, 6)))]
        result = _isolate(coefficients, pieces=pieces)
        interior = [event for event in result.candidates
                    if 0. < event.fraction < 1.]
        self.assertEqual(len(interior), 1, result)
        self.assertAlmostEqual(interior[0].fraction, .5, places=12)


if __name__ == "__main__":
    unittest.main()
