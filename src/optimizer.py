"""Multi-regime Black-Litterman portfolio optimization engine."""

from __future__ import annotations

import numpy as np
import cvxpy as cp


class RegimeBlackLittermanEngine:
    """Black-Litterman optimizer with regime-dependent hyperparameters.

    The engine maps a named market regime to a risk-aversion coefficient lambda
    and an uncertainty scaling tau, computes equilibrium implied returns via
    reverse optimization, blends them with subjective views using the
    Black-Litterman posterior, and solves a long-only constrained quadratic
    program for final portfolio weights.
    """

    def __init__(
        self,
        regime_risk_aversion: dict[str, float] | None = None,
        regime_tau: dict[str, float] | None = None,
        weight_cap: float = 0.35,
        ridge_epsilon: float = 1e-8,
    ) -> None:
        """Initialize regime configuration and numerical safeguards.

        Parameters
        ----------
        regime_risk_aversion:
            Mapping from regime label to lambda.
        regime_tau:
            Mapping from regime label to tau.
        weight_cap:
            Maximum portfolio weight allowed for any single asset.
        ridge_epsilon:
            Diagonal ridge used to stabilize covariance inversion.
        """
        self.regime_risk_aversion = regime_risk_aversion or {
            "BULL": 2.5,
            "NORMAL": 3.0,
            "BEAR": 4.5,
            "BEAR_CRASH": 6.5,
        }
        self.regime_tau = regime_tau or {
            "BULL": 0.025,
            "NORMAL": 0.05,
            "BEAR": 0.08,
            "BEAR_CRASH": 0.12,
        }
        self.weight_cap = float(weight_cap)
        self.ridge_epsilon = float(ridge_epsilon)

    def _validate_square_matrix(self, Sigma: np.ndarray) -> np.ndarray:
        """Validate a square covariance matrix.

        Parameters
        ----------
        Sigma:
            Symmetric covariance matrix.

        Returns
        -------
        np.ndarray
            Validated covariance matrix.
        """
        Sigma = np.asarray(Sigma, dtype=float)
        if Sigma.ndim != 2 or Sigma.shape[0] != Sigma.shape[1]:
            raise ValueError("Sigma must be a square matrix.")
        if not np.isfinite(Sigma).all():
            raise ValueError("Sigma must contain only finite values.")
        return 0.5 * (Sigma + Sigma.T)

    def _validate_vector(self, vector: np.ndarray, expected_size: int, name: str) -> np.ndarray:
        """Validate a one-dimensional vector.

        Parameters
        ----------
        vector:
            Input vector.
        expected_size:
            Required dimension length.
        name:
            Human-readable name used in error messages.

        Returns
        -------
        np.ndarray
            Validated vector.
        """
        vector = np.asarray(vector, dtype=float).reshape(-1)
        if vector.size != expected_size:
            raise ValueError(f"{name} must have length {expected_size}.")
        if not np.isfinite(vector).all():
            raise ValueError(f"{name} must contain only finite values.")
        return vector

    def get_regime_parameters(self, regime: str) -> tuple[float, float]:
        """Return the risk-aversion and tau parameters for a regime.

        Parameters
        ----------
        regime:
            Market regime label.

        Returns
        -------
        tuple[float, float]
            The pair (lambda, tau).
        """
        regime_key = str(regime).upper()
        lambda_risk = float(self.regime_risk_aversion.get(regime_key, self.regime_risk_aversion["NORMAL"]))
        tau = float(self.regime_tau.get(regime_key, self.regime_tau["NORMAL"]))
        return lambda_risk, tau

    def reverse_optimization(self, Sigma: np.ndarray, w_mkt: np.ndarray, lambda_risk: float) -> np.ndarray:
        """Infer equilibrium implied returns from market weights.

        Parameters
        ----------
        Sigma:
            Covariance matrix with shape (N, N).
        w_mkt:
            Market-capitalization weights with shape (N,).
        lambda_risk:
            Risk-aversion coefficient.

        Returns
        -------
        np.ndarray
            Implied equilibrium return vector Pi.
        """
        Sigma = self._validate_square_matrix(Sigma)
        N = Sigma.shape[0]
        w_mkt = self._validate_vector(w_mkt, N, "w_mkt")
        if not np.isclose(np.sum(w_mkt), 1.0):
            w_mkt = w_mkt / np.sum(w_mkt)
        Pi = float(lambda_risk) * (Sigma @ w_mkt)
        return Pi

    def build_view_uncertainty(
        self,
        P: np.ndarray,
        Sigma: np.ndarray,
        tau: float,
        view_confidences: np.ndarray,
    ) -> np.ndarray:
        """Construct the Black-Litterman view uncertainty matrix Omega.

        Parameters
        ----------
        P:
            View loading matrix with shape (K, N).
        Sigma:
            Covariance matrix with shape (N, N).
        tau:
            Market uncertainty scalar.
        view_confidences:
            Confidence levels for each view, in the open interval (0, 1].

        Returns
        -------
        np.ndarray
            Diagonal view uncertainty matrix Omega.
        """
        P = np.asarray(P, dtype=float)
        Sigma = self._validate_square_matrix(Sigma)
        if P.ndim != 2 or P.shape[1] != Sigma.shape[0]:
            raise ValueError("P must have shape (K, N) and align with Sigma.")

        K = P.shape[0]
        view_confidences = self._validate_vector(view_confidences, K, "view_confidences")
        view_confidences = np.clip(view_confidences, 1e-3, 1.0)

        projected_variance = np.diag(P @ (tau * Sigma + self.ridge_epsilon * np.eye(Sigma.shape[0])) @ P.T)
        uncertainty_scale = (1.0 - view_confidences) / view_confidences
        omega_diagonal = np.maximum(projected_variance * uncertainty_scale, self.ridge_epsilon)
        Omega = np.diag(omega_diagonal)
        return Omega

    def posterior_expected_returns(
        self,
        Pi: np.ndarray,
        Sigma: np.ndarray,
        P: np.ndarray,
        Q: np.ndarray,
        Omega: np.ndarray,
        tau: float,
    ) -> np.ndarray:
        """Blend equilibrium returns and views into a posterior mean vector.

        Parameters
        ----------
        Pi:
            Implied equilibrium return vector with shape (N,).
        Sigma:
            Covariance matrix with shape (N, N).
        P:
            View loading matrix with shape (K, N).
        Q:
            View return vector with shape (K,).
        Omega:
            View uncertainty matrix with shape (K, K).
        tau:
            Market uncertainty scalar.

        Returns
        -------
        np.ndarray
            Posterior expected return vector mu_BL.
        """
        Sigma = self._validate_square_matrix(Sigma)
        N = Sigma.shape[0]
        Pi = self._validate_vector(Pi, N, "Pi")
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[1] != N:
            raise ValueError("P must have shape (K, N) and align with Sigma.")
        K = P.shape[0]
        Q = self._validate_vector(Q, K, "Q")
        Omega = self._validate_square_matrix(Omega)
        if Omega.shape[0] != K:
            raise ValueError("Omega must have shape (K, K).")

        tau_Sigma = tau * Sigma + self.ridge_epsilon * np.eye(N)
        tau_Sigma = 0.5 * (tau_Sigma + tau_Sigma.T)
        Omega = Omega + self.ridge_epsilon * np.eye(K)
        Omega = 0.5 * (Omega + Omega.T)

        tau_Sigma_inv = np.linalg.inv(tau_Sigma)
        Omega_inv = np.linalg.inv(Omega)
        posterior_precision = tau_Sigma_inv + P.T @ Omega_inv @ P
        posterior_precision = 0.5 * (posterior_precision + posterior_precision.T)
        posterior_rhs = tau_Sigma_inv @ Pi + P.T @ Omega_inv @ Q
        mu_BL = np.linalg.solve(posterior_precision, posterior_rhs)
        return mu_BL

    def solve_constrained_portfolio(
        self,
        mu_BL: np.ndarray,
        Sigma: np.ndarray,
        lambda_risk: float,
    ) -> np.ndarray:
        """Solve the long-only fully invested portfolio optimization problem.

        Parameters
        ----------
        mu_BL:
            Posterior expected return vector with shape (N,).
        Sigma:
            Covariance matrix with shape (N, N).
        lambda_risk:
            Risk-aversion coefficient used in the mean-variance objective.

        Returns
        -------
        np.ndarray
            Optimal long-only portfolio weights.
        """
        Sigma = self._validate_square_matrix(Sigma)
        N = Sigma.shape[0]
        mu_BL = self._validate_vector(mu_BL, N, "mu_BL")

        if self.weight_cap * N < 1.0:
            raise ValueError("weight_cap is too restrictive to satisfy the fully invested constraint.")

        Sigma_psd = Sigma + self.ridge_epsilon * np.eye(N)
        Sigma_psd = 0.5 * (Sigma_psd + Sigma_psd.T)

        w = cp.Variable(N)
        objective = cp.Maximize(mu_BL @ w - 0.5 * float(lambda_risk) * cp.quad_form(w, Sigma_psd))
        constraints = [cp.sum(w) == 1.0, w >= 0.0, w <= self.weight_cap]
        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.OSQP, verbose=False)

        if w.value is None:
            raise RuntimeError("OSQP failed to solve the constrained optimization problem.")

        weights = np.asarray(w.value, dtype=float).reshape(-1)
        weights = np.clip(weights, 0.0, self.weight_cap)
        weights = weights / np.sum(weights)
        return weights

    def optimize(
        self,
        Sigma: np.ndarray,
        w_mkt: np.ndarray,
        P: np.ndarray,
        Q: np.ndarray,
        view_confidences: np.ndarray,
        regime: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Execute the full regime-aware Black-Litterman pipeline.

        Parameters
        ----------
        Sigma:
            Denoised covariance matrix with shape (N, N).
        w_mkt:
            Market-capitalization weights with shape (N,).
        P:
            View loading matrix with shape (K, N).
        Q:
            View return vector with shape (K,).
        view_confidences:
            Confidence levels for the views.
        regime:
            Regime label used to select lambda and tau.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, float, float]
            Final weights, posterior returns, implied returns, lambda, and tau.
        """
        lambda_risk, tau = self.get_regime_parameters(regime)
        Pi = self.reverse_optimization(Sigma, w_mkt, lambda_risk)
        Omega = self.build_view_uncertainty(P, Sigma, tau, view_confidences)
        mu_BL = self.posterior_expected_returns(Pi, Sigma, P, Q, Omega, tau)
        weights = self.solve_constrained_portfolio(mu_BL, Sigma, lambda_risk)
        return weights, mu_BL, Pi, lambda_risk, tau
