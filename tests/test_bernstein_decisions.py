"""Analytic controls for the signed projection and screening tree."""
import json
import math
from pathlib import Path
import unittest
import numpy as np
from studies.wave2.bernstein import (
    LazyBernsteinCertifier, cheb_to_bernstein_nd, split_bernstein_nd,
    restrict_bernstein_nd, coeff_vec_to_cheb_tensor, build_design_matrix,
    eval_bernstein_nd,
)


class BernsteinDecisions(unittest.TestCase):
    def test_archived_probability_from_direct_flags(self):
        root = Path(__file__).resolve().parents[1]
        inputs = json.loads((root / "studies/wave2/audit-inputs.json").read_bytes())
        archive = json.loads((root / "docs/data/wave2-studies.json").read_bytes())
        live = archive["w2_d4_bernstein_audit"]["live"]
        sample = inputs["strategy5_gravity_mission"]
        flags = sample["oracle_hit_flags"]
        self.assertEqual((len(flags), sum(flags)), (512, 275))
        solar = inputs["solar_proposal"]
        sigma = 1.15 * solar["sd"]
        rng = np.random.default_rng(83150801)
        states = rng.normal(size=(512, 6))
        selection = rng.random(512)
        offsets = rng.normal(size=512)
        contributions = []
        for state, selection_i, offset, hit in zip(states, selection, offsets, flags):
            y = state[1:]
            terms = [1., *y, *(y[i]*y[j] for i in range(5) for j in range(i+1))]
            center = sample["anchor_shift_sigma"] + math.fsum(
                a*b for a, b in zip(solar["coeff"], terms))
            x = state[0] if selection_i < 0.1 else center + sigma*offset
            prior = math.exp(-0.5*x*x)
            narrow = math.exp(-0.5*((x-center)/sigma)**2)/sigma
            contributions.append(hit*prior/(0.1*prior + 0.9*narrow))
        mean = math.fsum(contributions)/len(flags)
        se = math.sqrt(math.fsum((c-mean)**2 for c in contributions)/(512*511))
        np.testing.assert_allclose([mean, se], [live["p"], live["se"]], rtol=1e-10, atol=0)

    def test_subdivision_and_cell_bounds(self):
        basis = np.array([2., 0., 0.5])
        b = cheb_to_bernstein_nd(basis)
        np.testing.assert_array_equal(b, [2.5, 0.5, 2.5])
        np.testing.assert_array_equal(split_bernstein_nd(b, 0),
                                      [[2.5, 1.5, 1.5], [1.5, 1.5, 2.5]])
        c = np.array([[2., 1.], [0., 0.], [0.5, 0.]])
        for n in (4, 8, 16):
            for i in range(n):
                for j in range(n):
                    x, y = 2*i/n - 1, 2*j/n - 1
                    hi = x + 2/n
                    expected = [[1.5 + q + z for z in (y, y + 2/n)]
                                for q in (x*x, x*hi, hi*hi)]
                    actual = restrict_bernstein_nd(cheb_to_bernstein_nd(c),
                        [(i/n, (i+1)/n), (j/n, (j+1)/n)])
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)

    def test_signed_range_and_strict_margins(self):
        for lo, hi, verdict in [(-2, 3, -1), (-3, -2, 0), (2, 3, 0),
                                (-0.5, 0.75, 1), (-1, 0, -1), (0, 1, -1)]:
            tree = LazyBernsteinCertifier([lo, hi], 1, max_depth=0)
            self.assertEqual(tree.root["leaf_status"], verdict)
        # Exact binary64 equalities at both strict margins.
        for value, margin in [(0.75, 0.4375), (1.25, 0.5625)]:
            tree = LazyBernsteinCertifier([value], 1, tau_g=margin, max_depth=22)
            self.assertIsNone(tree.root["leaf_status"])
            tree._init_node_status(tree.root, 22)
            self.assertEqual(tree.root["leaf_status"], -1)

    def test_outside_first_coordinate_takes_precedence(self):
        pts = np.full((4, 6), 0.5)
        pts[0, :2] = [-1, 2]
        pts[1, 1] = 2
        pts[2, 0] = 1
        pts[3, 0] = 0
        tree = LazyBernsteinCertifier(np.zeros((1,)*6), 1)
        hit, miss, boundary, _ = tree.classify_points(pts, np.zeros(4))
        np.testing.assert_array_equal(hit, [False, False, True, True])
        np.testing.assert_array_equal(miss, [True, False, False, False])
        np.testing.assert_array_equal(boundary, [False, True, False, False])

    def test_all_27_design_columns(self):
        u = np.linspace(-1, 1, 54).reshape(9, 6)
        design = build_design_matrix(u[:, 0], u[:, 1:], 6)
        for column, coeff in enumerate(np.eye(27)):
            b = cheb_to_bernstein_nd(coeff_vec_to_cheb_tensor(coeff, 6))
            self.assertEqual(b.shape, (7, 3, 3, 3, 3, 3))
            np.testing.assert_allclose(eval_bernstein_nd(b, (u+1)/2),
                                       design[:, column], rtol=0, atol=5e-14)
