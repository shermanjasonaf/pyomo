# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""
Tests PyROS decision rule interface object.
"""

import pyomo.common.unittest as unittest
from pyomo.common.dependencies import numpy as np
from pyomo.common.dependencies import numpy_available
from pyomo.contrib.pyros.dr_interface import PolynomialDecisionRule
from pyomo.core.base import ConcreteModel, Param
from pyomo.core.expr import SumExpression

if not numpy_available:
    raise unittest.SkipTest("PyROS decision rule interface tests require numpy")


class TestConstructor(unittest.TestCase):
    def test_constructor_empty_coeffs_dict(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=0, num_uncertain_params=3, coeffs_dict={}
        )
        self.assertEqual(dri.num_recourse_vars, 0)
        self.assertEqual(dri.num_uncertain_params, 3)
        self.assertEqual(dri.coeffs_dict, {})
        exc_str = r"Coefficients dict.*2 recourse variables.*cannot be empty"
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2, num_uncertain_params=3, coeffs_dict={}
            )

    def test_constructor_arg_types(self):
        exc_str = r"Argument `num_recourse_vars=2.0`.*integer type.*got type:.*float"
        with self.assertRaisesRegex(TypeError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2.0,
                num_uncertain_params=3,
                coeffs_dict={0.0: (np.array([[]]), np.array([[1.0, 1.5]]))},
            )
        exc_str = r"Argument `num_uncertain_params='3.0'`.*integer type.*got type:.*str"
        with self.assertRaisesRegex(TypeError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params="3.0",
                coeffs_dict={0.0: (np.array([[]]), np.array([[1.0, 1.5]]))},
            )
        with self.assertRaisesRegex(TypeError, r"Key.*0.0.*acceptable integer type"):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=3,
                coeffs_dict={0.0: (np.array([[]]), np.array([[1.0, 1.5]]))},
            )

    def test_constructor_degree_0(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=3,
            coeffs_dict={0: (np.array([[]]), np.array([[1.0], [1.5]]))},
        )
        self.assertEqual(dri.num_recourse_vars, 2)
        self.assertEqual(dri.num_uncertain_params, 3)
        self.assertEqual(list(dri.coeffs_dict.keys()), [0])
        np.testing.assert_equal(dri.coeffs_dict[0][0], np.array([[]]))
        np.testing.assert_equal(dri.coeffs_dict[0][1], np.array([[1], [1.5]]))

        exc_str = (
            r"Shape of coefficients.*degree 0.*"
            r".*1 recourse variables.*3 uncertain parameters.*"
            r"should be \(1, 1\).*"
            r"got: \(2, 1\)"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=1,
                num_uncertain_params=3,
                # extra row of coefficients
                coeffs_dict={0: (np.array([[]]), np.array([[1.0], [1.5]]))},
            )

        exc_str = (
            r"Uncertain parameter positional indices.*degree 0.*"
            r"Expected.*shape \(1, 0\).*Got.*shape \(1,\)"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=3,
                # index should be empty array
                coeffs_dict={0: (np.array([0]), np.array([[1.0], [1.5]]))},
            )

    def test_constructor_degree_1(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.array([[1.0], [1.5]])),
                1: (
                    np.array([[0], [1], [2]]),
                    np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                ),
            },
        )
        self.assertEqual(dri.num_recourse_vars, 2)
        self.assertEqual(dri.num_uncertain_params, 3)
        self.assertEqual(list(dri.coeffs_dict.keys()), [0, 1])
        np.testing.assert_equal(dri.coeffs_dict[0][0], np.array([[]]))
        np.testing.assert_equal(dri.coeffs_dict[0][1], np.array([[1], [1.5]]))
        np.testing.assert_equal(dri.coeffs_dict[1][0], np.array([[0], [1], [2]]))
        np.testing.assert_equal(
            dri.coeffs_dict[1][1], np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]])
        )

        exc_str = (
            r"Uncertain parameter.*indices.*degree 1.*"
            r"2 recourse variables.*3 uncertain parameters"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=3,
                coeffs_dict={
                    0: (np.array([[]]), np.array([[1.0], [1.5]])),
                    1: (
                        # index [2] is missing
                        np.array([[0], [1]]),
                        np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                    ),
                },
            )

        exc_str = (
            r"Shape of coefficients.*degree 1.*2 recourse variables.*"
            r"3 uncertain parameters.*"
            r"should be \(2, 3\).*got: \(1, 3\)"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=3,
                coeffs_dict={
                    0: (np.array([[]]), np.array([[1.0], [1.5]])),
                    # missing row of affine coefficients
                    1: (np.array([[0], [1], [2]]), np.array([[0.0, 1e-4, 2.0]])),
                },
            )

        exc_str = (
            r"Uncertain parameter.*indices.*degree 1.*"
            r"2 recourse variables.*2 uncertain parameters"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=2,
                coeffs_dict={
                    0: (np.array([[]]), np.array([[1.0], [1.5]])),
                    1: (
                        # extra index [2]
                        np.array([[0], [1], [2]]),
                        np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                    ),
                },
            )

    def test_constructor_degree_2(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.array([[1.0], [1.5]])),
                1: (
                    np.array([[0], [1], [2]]),
                    np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                ),
                2: (
                    np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                    np.array([[1e-4, 1e-2, 100, 20, 2000, 0.0], [1, 2, 3, 4, 5, 6]]),
                ),
            },
        )
        self.assertEqual(dri.num_recourse_vars, 2)
        self.assertEqual(dri.num_uncertain_params, 3)
        self.assertEqual(list(dri.coeffs_dict.keys()), [0, 1, 2])
        np.testing.assert_equal(dri.coeffs_dict[0][0], np.array([[]]))
        np.testing.assert_equal(dri.coeffs_dict[1][0], np.array([[0], [1], [2]]))
        np.testing.assert_equal(
            dri.coeffs_dict[2][0],
            np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
        )
        np.testing.assert_equal(dri.coeffs_dict[0][1], np.array([[1], [1.5]]))
        np.testing.assert_equal(
            dri.coeffs_dict[1][1], np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]])
        )
        np.testing.assert_equal(
            dri.coeffs_dict[2][1],
            np.array([[1e-4, 1e-2, 100, 20, 2000, 0.0], [1, 2, 3, 4, 5, 6]]),
        )

        exc_str = (
            r"Shape of coefficients.*degree 2.*2 recourse variables.*"
            r"3 uncertain parameters.*"
            r"should be \(2, 6\).*got: \(1, 6\)"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=3,
                coeffs_dict={
                    0: (np.array([[]]), np.array([[1.0], [1.5]])),
                    1: (
                        np.array([[0], [1], [2]]),
                        np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                    ),
                    2: (
                        np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                        # missing row of quadratic coefficients
                        np.array([[1e-4, 1e-2, 100, 20, 2000, 0.0]]),
                    ),
                },
            )

        exc_str = (
            r"(?s)Uncertain parameter positional indices.*degree 2.*"
            r"Expected.*shape \(6, 2\).*Got.*shape \(5, 2\).*"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                num_recourse_vars=2,
                num_uncertain_params=3,
                coeffs_dict={
                    0: (np.array([[]]), np.array([[1.0], [1.5]])),
                    1: (
                        np.array([[0], [1], [2]]),
                        np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                    ),
                    2: (
                        # index [2, 2] missing
                        np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2]]),
                        np.array(
                            [[1e-4, 1e-2, 100, 20, 2000, 0.0], [1, 2, 3, 4, 5, 6]]
                        ),
                    ),
                },
            )

    def test_constructor_zero_recourse_vars(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=0,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.empty((0, 1))),
                1: (np.array([[0], [1], [2]]), np.empty((0, 3))),
                2: (
                    np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                    np.empty((0, 6)),
                ),
            },
        )
        self.assertEqual(dri.num_recourse_vars, 0)
        self.assertEqual(dri.num_uncertain_params, 3)
        self.assertEqual(list(dri.coeffs_dict.keys()), [0, 1, 2])
        np.testing.assert_equal(dri.coeffs_dict[0][0], np.array([[]]))
        np.testing.assert_equal(dri.coeffs_dict[1][0], np.array([[0], [1], [2]]))
        np.testing.assert_equal(
            dri.coeffs_dict[2][0],
            np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
        )
        self.assertEqual(dri.coeffs_dict[0][1].shape, (0, 1))
        self.assertEqual(dri.coeffs_dict[1][1].shape, (0, 3))
        self.assertEqual(dri.coeffs_dict[2][1].shape, (0, 6))

    def test_constructor_zero_uncertain_params(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=0,
            coeffs_dict={
                0: (np.empty((1, 0)), np.array([[1.0], [1.5]])),
                1: (np.empty((0, 1)), np.empty((2, 0))),
                2: (np.empty((0, 2)), np.empty((2, 0))),
            },
        )
        self.assertEqual(dri.num_recourse_vars, 2)
        self.assertEqual(dri.num_uncertain_params, 0)
        self.assertEqual(list(dri.coeffs_dict.keys()), [0, 1, 2])
        self.assertEqual(dri.coeffs_dict[0][0].shape, (1, 0))
        self.assertEqual(dri.coeffs_dict[1][0].shape, (0, 1))
        self.assertEqual(dri.coeffs_dict[2][0].shape, (0, 2))
        np.testing.assert_equal(dri.coeffs_dict[0][1], np.array([[1.0], [1.5]]))
        self.assertEqual(dri.coeffs_dict[1][1].shape, (2, 0))
        self.assertEqual(dri.coeffs_dict[2][1].shape, (2, 0))

    def test_constructor_zero_recourse_vars_zero_params(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=0,
            num_uncertain_params=0,
            coeffs_dict={
                0: (np.empty((1, 0)), np.empty((0, 1))),
                1: (np.empty((0, 1)), np.empty((0, 0))),
                2: (np.empty((0, 2)), np.empty((0, 0))),
            },
        )
        self.assertEqual(dri.num_recourse_vars, 0)
        self.assertEqual(dri.num_uncertain_params, 0)
        self.assertEqual(list(dri.coeffs_dict.keys()), [0, 1, 2])
        self.assertEqual(dri.coeffs_dict[0][0].shape, (1, 0))
        self.assertEqual(dri.coeffs_dict[1][0].shape, (0, 1))
        self.assertEqual(dri.coeffs_dict[2][0].shape, (0, 2))
        self.assertEqual(dri.coeffs_dict[0][1].shape, (0, 1))
        self.assertEqual(dri.coeffs_dict[1][1].shape, (0, 0))
        self.assertEqual(dri.coeffs_dict[2][1].shape, (0, 0))


class TestEvaluateDecisionRule(unittest.TestCase):
    def test_evaluate_dr(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.array([[1.0], [1.5]])),
                1: (
                    np.array([[0], [1], [2]]),
                    np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                ),
                2: (
                    np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                    np.array([[1e-4, 1e-2, 100, 20, 2000, 0.0], [1, 2, 3, 4, 5, 6]]),
                ),
            },
        )
        np.testing.assert_almost_equal(dri.evaluate([0, 0, 0]), [1.0, 1.5])
        np.testing.assert_almost_equal(dri.evaluate([[0, 0, 0]]), [[1.0, 1.5]])
        np.testing.assert_almost_equal(
            dri.evaluate([0.5, 0.5, 0.5]),
            [
                1.0
                + (0.0 + 1e-4 + 2.0) * 0.5
                + (1e-4 + 1e-2 + 100 + 20 + 2000 + 0.0) * 0.25,
                1.5 + (0.0 + 1.3 + 1000) * 0.5 + (1 + 2 + 3 + 4 + 5 + 6) * 0.25,
            ],
        )
        np.testing.assert_almost_equal(
            dri.evaluate([0.6, 0.5, 0.7]),
            [
                1.0
                + (0.0 * 0.6 + 1e-4 * 0.5 + 2.0 * 0.7)
                + (
                    1e-4 * 0.36
                    + 1e-2 * 0.3
                    + 100 * 0.42
                    + 20 * 0.25
                    + 2000 * 0.35
                    + 0.0 * 0.49
                ),
                1.5
                + (0.0 * 0.6 + 1.3 * 0.5 + 1000 * 0.7)
                + (1 * 0.36 + 2 * 0.3 + 3 * 0.42 + 4 * 0.25 + 5 * 0.35 + 6 * 0.49),
            ],
        )
        np.testing.assert_almost_equal(
            dri.evaluate([[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1]]),
            [
                [1.0, 1.5],
                [
                    1.0 + (1e-4 + 2.0) * 0.5 + (1e-4 + 1e-2 + 100 + 20 + 2000) * 0.25,
                    1.5 + (1.3 + 1000) * 0.5 + (1 + 2 + 3 + 4 + 5 + 6) * 0.25,
                ],
                [
                    1.0 + 1e-4 + 2.0 + 1e-4 + 1e-2 + 100 + 20 + 2000 + 0.0,
                    1.5 + 1.3 + 1000 + 1 + 2 + 3 + 4 + 5 + 6,
                ],
            ],
        )

        exc_str = (
            r"Input.*parameter values should have.*3 entries.*last axis.*"
            r"cast to an array of shape \(2,\), so there are 2 entries"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.evaluate([0, 0])
        exc_str = (
            r"Input.*parameter values should have.*3 entries.*last axis.*"
            r"cast to an array of shape \(1, 2\), so there are 2 entries"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.evaluate([[0, 0]])

    def test_evaluate_dr_zero_uncertain_params(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=0,
            coeffs_dict={
                0: (np.empty((1, 0)), np.array([[1.0], [1.5]])),
                1: (np.empty((0, 1)), np.empty((2, 0))),
                2: (np.empty((0, 2)), np.empty((2, 0))),
            },
        )
        np.testing.assert_almost_equal(dri.evaluate([]), np.array([1.0, 1.5]))
        np.testing.assert_almost_equal(
            dri.evaluate([[], []]), np.array([[1.0, 1.5], [1.0, 1.5]])
        )
        exc_str = (
            r"Input.*parameter values should have.*0 entries.*last axis.*"
            r"cast to an array of shape \(1, 2\), so there are 2 entries"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.evaluate([[0, 0]])

    def test_evaluate_dr_zero_recourse_vars(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=0,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.empty((0, 1))),
                1: (np.array([[0], [1], [2]]), np.empty((0, 3))),
                2: (
                    np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                    np.empty((0, 6)),
                ),
            },
        )
        np.testing.assert_equal(dri.evaluate([0, 0, 0]), np.empty((0,)))
        np.testing.assert_equal(dri.evaluate([[0, 0, 0]]), np.empty((1, 0)))

        exc_str = (
            r"Input.*parameter values should have.*3 entries.*last axis.*"
            r"cast to an array of shape \(2,\), so there are 2 entries"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.evaluate([0, 0])

        exc_str = (
            r"Input.*parameter values should have.*3 entries.*last axis.*"
            r"cast to an array of shape \(3, 2\), so there are 2 entries"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.evaluate(np.zeros((3, 2)))

    def test_evaluate_dr_empty_coeffs_dict(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=0, num_uncertain_params=3, coeffs_dict={}
        )
        np.testing.assert_equal(dri.evaluate([0, 0, 0]), np.empty((0,)))
        np.testing.assert_equal(dri.evaluate([[0, 0, 0]]), np.empty((1, 0)))
        exc_str = (
            r"Input.*parameter values should have.*3 entries.*last axis.*"
            r"cast to an array of shape \(3, 2\), so there are 2 entries"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.evaluate(np.zeros((3, 2)))


class TestToPyomoExpression(unittest.TestCase):
    def test_dr_to_expression(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.array([[1.0], [1.5]])),
                1: (
                    np.array([[0], [1], [2]]),
                    np.array([[0.0, 1e-4, 2.0], [0.0, 1.3, 1000]]),
                ),
                2: (
                    np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                    np.array([[2e-4, 1e-2, 100, 20, 2000, 0.0], [1, 2, 3, 4, 5, 6]]),
                ),
            },
        )
        m = ConcreteModel()
        m.p = Param(range(3), mutable=True, initialize=0.5)
        exprs = dri.to_pyomo_expressions(list(m.p.values()))
        self.assertEqual(len(exprs), 2)
        self.assertExpressionsEqual(
            exprs[0],
            SumExpression(
                [
                    np.float64(1.0),
                    np.float64(0.0) * m.p[0],
                    np.float64(1e-4) * m.p[1],
                    np.float64(2.0) * m.p[2],
                    np.float64(2e-4) * (m.p[0] * m.p[0]),
                    np.float64(1e-2) * (m.p[0] * m.p[1]),
                    np.float64(100) * (m.p[0] * m.p[2]),
                    np.float64(20) * (m.p[1] * m.p[1]),
                    np.float64(2000) * (m.p[1] * m.p[2]),
                    np.float64(0.0) * (m.p[2] * m.p[2]),
                ]
            ),
        )
        self.assertExpressionsEqual(
            exprs[1],
            SumExpression(
                [
                    np.float64(1.5),
                    np.float64(0.0) * m.p[0],
                    np.float64(1.3) * m.p[1],
                    np.float64(1000) * m.p[2],
                    np.float64(1) * (m.p[0] * m.p[0]),
                    np.float64(2) * (m.p[0] * m.p[1]),
                    np.float64(3) * (m.p[0] * m.p[2]),
                    np.float64(4) * (m.p[1] * m.p[1]),
                    np.float64(5) * (m.p[1] * m.p[2]),
                    np.float64(6) * (m.p[2] * m.p[2]),
                ]
            ),
        )

        exc_str = "Argument `uncertain_params` should be of length 3.*got.*length 0"
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.to_pyomo_expressions([])

    def test_dr_to_expression_zero_recourse_vars(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=0,
            num_uncertain_params=3,
            coeffs_dict={
                0: (np.array([[]]), np.empty((0, 1))),
                1: (np.array([[0], [1], [2]]), np.empty((0, 3))),
                2: (
                    np.array([[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]]),
                    np.empty((0, 6)),
                ),
            },
        )
        m = ConcreteModel()
        m.p = Param(range(3), mutable=True, initialize=0.5)
        self.assertEqual(dri.to_pyomo_expressions(list(m.p.values())), [])

        exc_str = "Argument `uncertain_params` should be of length 3.*got.*length 0"
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.to_pyomo_expressions([])

    def test_dr_to_expression_zero_uncertain_params(self):
        dri = PolynomialDecisionRule(
            num_recourse_vars=2,
            num_uncertain_params=0,
            coeffs_dict={
                0: (np.empty((1, 0)), np.array([[1.0], [1.5]])),
                1: (np.empty((0, 1)), np.empty((2, 0))),
                2: (np.empty((0, 2)), np.empty((2, 0))),
            },
        )
        exprs = dri.to_pyomo_expressions([])
        self.assertEqual(len(exprs), 2)
        self.assertExpressionsEqual(exprs[0], SumExpression([np.float64(1.0)]))
        self.assertExpressionsEqual(exprs[1], SumExpression([np.float64(1.5)]))

        m = ConcreteModel()
        m.p = Param(range(2), initialize=1, mutable=True)
        exc_str = "Argument `uncertain_params` should be of length 0.*got.*length 2"
        with self.assertRaisesRegex(ValueError, exc_str):
            dri.to_pyomo_expressions(list(m.p.values()))


if __name__ == "__main__":
    unittest.main()
