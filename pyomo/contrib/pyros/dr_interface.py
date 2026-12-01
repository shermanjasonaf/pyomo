# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""
Interfaces to decision rules returned by the PyROS solver.
"""

import itertools as it

from pyomo.common.dependencies import numpy as np
from pyomo.core.expr import SumExpression
from pyomo.core.util import prod


class PolynomialDecisionRule:
    """
    Interface to a polynomial decision rule (recourse policy)
    approximation for evaluating the recourse variables
    of a robust optimization problem as a function of the problem's
    uncertain parameters.

    Parameters
    ----------
    num_recourse_vars : int
        Number of recourse variables that are subject to the
        decision rule.
    num_uncertain_params : int
        Number of uncertain parameters involved in the
        decision rule.
    coeffs_dict : dict[int, (numpy.ndarray, numpy.ndarray)]
        Each entry maps a monomial degree `d` to two 2D arrays.
        Let `K_d` be the number of combinations, with replacement,
        of `d` of the ``num_unc_params`` uncertain parameters.
        The first array is an array of shape
        (`K_d`, `d`) containing positional indices of uncertain
        parameters involved in the monomials.
        The second array is an array of shape
        (``num_recourse_vars``, `K_d`) containing the
        monomial coefficients.
        At construction, the dict and arrays are copied.
    """

    def __init__(self, num_recourse_vars, num_uncertain_params, coeffs_dict):
        """Initialize self (see class docstring)."""
        self._num_recourse_vars = num_recourse_vars
        self._num_uncertain_params = num_uncertain_params
        self._coeffs_dict = {}
        for deg, (idxs, coef) in coeffs_dict.items():
            monomial_idx_combos = np.array(
                list(it.combinations_with_replacement(range(num_uncertain_params), deg))
            )
            if not np.all(np.unique(idxs, axis=0) == monomial_idx_combos):
                raise ValueError
            if coef.shape != (num_recourse_vars, len(monomial_idx_combos)):
                raise ValueError
            self._coeffs_dict[deg] = (idxs.copy(), coef.copy())

    @property
    def coeffs_dict(self):
        """
        dict[int, (numpy.ndarray, numpy.ndarray)] : Each entry maps
        a monomial degree `d` to two 2D arrays.
        Let `K_d` be the number of combinations, with replacement,
        of `d` of the ``self.num_unc_params`` uncertain parameters.
        The first array is an array of shape
        (`K_d`, `d`) containing positional indices of uncertain
        parameters involved in the monomials.
        The second array is an array of shape
        (``self.num_recourse_vars``, `K_d`) containing the
        monomial coefficients.
        """
        return self._coeffs_dict

    @property
    def num_recourse_vars(self):
        """
        int : Number of recourse variables that are subject to the
        decision rule.
        """
        return self._num_recourse_vars

    @property
    def num_uncertain_params(self):
        """
        int : Number of uncertain parameters involved in the
        decision rule.
        """
        return self._num_uncertain_params

    def evaluate(self, uncertain_param_values):
        """
        Evaluate decision rules for a given uncertain parameter
        realization.

        Parameters
        ----------
        values_arr : (..., ``self.num_uncertain_params``) array_like
            Uncertain parameter realizations at which to evaluate the
            decision rules.

        Returns
        -------
        (..., ``self.num_recourse_vars``) numpy.ndarray
            Decision rule evaluations.
        """
        values_arr = np.array(uncertain_param_values)
        if values_arr.shape[-1] != self.num_uncertain_params:
            raise ValueError
        return np.zeros((*values_arr.shape[:-1], self.num_recourse_vars)) + sum(
            (
                np.broadcast_to(
                    coeffs[:, 0].T, (*values_arr.shape[:-1], self.num_recourse_vars)
                )
                if deg == 0
                else np.prod(values_arr[..., idxs], axis=-1) @ coeffs.T
            )
            for deg, (idxs, coeffs) in self.coeffs_dict.items()
        )

    def to_pyomo_expressions(self, uncertain_params):
        """
        Cast the decision rule to a list of Pyomo expressions
        in the uncertain parameters.

        Parameters
        ----------
        uncertain_params : array_like of VarData or ParamData
            Uncertain parameter modeling objects to use
            for monomials of the decision rule polynomial.
            Should be castable to an array of shape
            (``self.num_uncertain_params``,).

        Returns
        -------
        decision_rule_exprs : list of SumExpression
            Decision rule expressions. List is of length equal to
            ``self.num_recourse_vars``.
        """
        if len(uncertain_params) != self.num_uncertain_params:
            raise ValueError
        params_arr = np.array(uncertain_params)  # facilitate indexing
        expr_terms = [[] for _ in range(self.num_recourse_vars)]
        for deg, (idxs, coeffs) in self.coeffs_dict.items():
            for ss_idx, coeffs_row in enumerate(coeffs):
                expr_terms[ss_idx].extend(
                    [
                        coeffs_row[term_idx]
                        * prod([] if deg == 0 else params_arr[param_idxs])
                        for term_idx, param_idxs in enumerate(idxs)
                    ]
                )
        # use SumExpression to guarantee that all entries
        # are Pyomo expression objects
        return [SumExpression(terms) for terms in expr_terms]
