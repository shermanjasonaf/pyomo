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
    A representation of a polynomial decision rule (recourse policy)
    approximation for evaluating the recourse variables
    of a robust optimization problem as a function of the problem's
    uncertain parameters.

    This object does not store (references to) Pyomo modeling
    objects that represent the recourse variables or uncertain
    parameters. It is merely a container for the decision rule's
    polynomial coefficient values.

    Parameters
    ----------
    num_recourse_vars : int
        Number of recourse variables that are subject to the
        decision rule.
    num_uncertain_params : int
        Number of uncertain parameters involved in the
        decision rule.
    coeffs_dict : dict
        Each entry maps a monomial degree `d` (integer type)
        to a 2-tuple of 2D NumPy ndarrays.
        Let `K_d` be the number of combinations, with replacement,
        of `d` of the ``num_unc_params`` uncertain parameters.
        The first array is of shape (`K_d`, `d`) and contains
        positional indices of uncertain
        parameters involved in the monomials.
        The second array is of shape (``num_recourse_vars``, `K_d`)
        and contains the coefficients.
        At construction, the dict and arrays are copied.
    """

    def __init__(self, num_recourse_vars, num_uncertain_params, coeffs_dict):
        """Initialize self (see class docstring)."""
        if not isinstance(num_recourse_vars, (int, np.integer)):
            raise TypeError(
                f"Argument `{num_recourse_vars=}` is not of integer type "
                f"(got type: {type(num_recourse_vars).__name__!r})"
            )
        if not isinstance(num_uncertain_params, (int, np.integer)):
            raise TypeError(
                f"Argument `{num_uncertain_params=}` is not of integer type "
                f"(got type: {type(num_uncertain_params).__name__!r})"
            )
        self._num_recourse_vars = num_recourse_vars
        self._num_uncertain_params = num_uncertain_params
        self._coeffs_dict = {}
        for deg, (idxs, coef) in coeffs_dict.items():
            if not isinstance(deg, (int, np.integer)):
                raise TypeError(
                    f"Key {deg} of argument `coeffs_dict` is "
                    "not of an acceptable integer type "
                    f"(got type: {type(deg).__name__})."
                )
            idxs_arr = np.array(idxs, dtype=int)
            coef_arr = np.array(coef)
            if num_uncertain_params == 0 and deg > 0:
                # get right shape when there are no parameters
                monomial_idx_combos = np.zeros((num_uncertain_params, deg))
            else:
                monomial_idx_combos = np.array(
                    list(
                        it.combinations_with_replacement(
                            range(num_uncertain_params), deg
                        )
                    )
                )
            if not np.array_equal(idxs_arr, monomial_idx_combos):
                raise ValueError(
                    "Uncertain parameter positional indices for monomials "
                    f"of degree {deg} do not match expected combinations. "
                    f"for a decision rule with {num_recourse_vars} recourse variables "
                    f"and {num_uncertain_params} uncertain parameters. "
                    f"Expected: {monomial_idx_combos!r} (shape {monomial_idx_combos.shape}), "
                    f"Got: {idxs!r} (shape {idxs.shape})"
                )
            if coef_arr.shape != (num_recourse_vars, len(monomial_idx_combos)):
                raise ValueError(
                    f"Shape of coefficients array for degree {deg} "
                    f"for a decision rule with {num_recourse_vars} "
                    "recourse variables "
                    f"and {num_uncertain_params} uncertain parameters "
                    f"should be {(num_recourse_vars, len(monomial_idx_combos))} "
                    f"(got: {coef_arr.shape})"
                )
            self._coeffs_dict[deg] = (idxs_arr, coef_arr)

        # can't have empty dict if there are recourse variables to evaluate
        if num_recourse_vars > 0 and not self._coeffs_dict:
            raise ValueError(
                f"Coefficients dict for decision rule with {num_recourse_vars} "
                "recourse variables cannot be empty."
            )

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
        Evaluate decision rules, i.e., compute recourse variable
        values given uncertain parameter values.

        Parameters
        ----------
        uncertain_param_values : array_like of numbers.Real
            Numerical values of the uncertain parameter realization(s)
            at which to evaluate the decision rules.
            Should be of shape ``(..., self.num_uncertain_params)``.

        Returns
        -------
        (..., ``self.num_recourse_vars``) numpy.ndarray
            Decision rule evaluations.
        """
        values_arr = np.array(uncertain_param_values)
        if values_arr.shape[-1] != self.num_uncertain_params:
            raise ValueError(
                f"Input uncertain parameter values should have "
                f"{self.num_uncertain_params} entries along the last axis "
                "to match the recourse policy's number of uncertain parameters. "
                f"Input was cast to an array of shape {values_arr.shape}, "
                f"so there are {values_arr.shape[-1]} entries along the last axis."
            )
        # zeros array enforces correct return shape
        # in case coeffs dict is empty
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
            for terms of the decision rule polynomial.
            Should be castable to an array of shape
            (``self.num_uncertain_params``,).

        Returns
        -------
        decision_rule_exprs : list of SumExpression
            Decision rule expressions. List is of length equal to
            ``self.num_recourse_vars``.
        """
        if len(uncertain_params) != self.num_uncertain_params:
            raise ValueError(
                f"Argument `uncertain_params` should be of length "
                f"{self.num_uncertain_params} "
                "to match the decision rule's number of uncertain parameters; "
                f"got value of length {len(uncertain_params)}."
            )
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
