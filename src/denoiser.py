"""Random matrix theory denoising utilities for covariance matrices."""

from __future__ import annotations

import numpy as np


class RMTDenoiser:
    """Denoise a sample covariance matrix using Marchenko-Pastur filtering.

    The class converts a return matrix into a covariance estimate, performs an
    eigen-decomposition of the correlation matrix, identifies noise-dominated
    eigenvalues with the Marchenko-Pastur upper bound, and replaces the noisy
    spectrum with a constant residual eigenvalue while preserving the leading
    signal eigenmodes.
    """

    def __init__(self, ridge_epsilon: float = 1e-8, clip_floor: float = 1e-12) -> None:
        """Initialize the denoiser.

        Parameters
        ----------
        ridge_epsilon:
            Small diagonal ridge added when numerical stabilization is needed.
        clip_floor:
            Lower bound used when clipping correlation eigenvalues.
        """
        self.ridge_epsilon = float(ridge_epsilon)
        self.clip_floor = float(clip_floor)

    def _validate_returns(self, returns: np.ndarray) -> np.ndarray:
        """Validate a dense return matrix.

        Parameters
        ----------
        returns:
            Matrix of asset returns with shape (T, N), where T is the number of
            observations and N is the number of assets.

        Returns
        -------
        np.ndarray
            A floating-point copy of the validated return matrix.
        """
        returns = np.asarray(returns, dtype=float)
        if returns.ndim != 2:
            raise ValueError("returns must be a 2D matrix with shape (T, N).")
        if returns.shape[0] < 3 or returns.shape[1] < 2:
            raise ValueError("returns must contain at least 3 observations and 2 assets.")
        if not np.isfinite(returns).all():
            raise ValueError("returns must not contain NaN or infinite values.")
        return returns

    def compute_sample_covariance(self, returns: np.ndarray) -> np.ndarray:
        """Estimate the sample covariance matrix.

        Parameters
        ----------
        returns:
            Return matrix with shape (T, N).

        Returns
        -------
        np.ndarray
            Sample covariance matrix Sigma with shape (N, N).
        """
        returns = self._validate_returns(returns)
        centered_returns = returns - returns.mean(axis=0, keepdims=True)
        Sigma = np.cov(centered_returns, rowvar=False, ddof=1)
        Sigma = np.asarray(Sigma, dtype=float)
        Sigma = 0.5 * (Sigma + Sigma.T)
        return Sigma

    def compute_correlation_matrix(self, Sigma: np.ndarray) -> np.ndarray:
        """Convert a covariance matrix into a correlation matrix.

        Parameters
        ----------
        Sigma:
            Symmetric covariance matrix with shape (N, N).

        Returns
        -------
        np.ndarray
            Correlation matrix with unit diagonal.
        """
        Sigma = np.asarray(Sigma, dtype=float)
        if Sigma.ndim != 2 or Sigma.shape[0] != Sigma.shape[1]:
            raise ValueError("Sigma must be a square covariance matrix.")
        diagonal = np.clip(np.diag(Sigma), self.clip_floor, None)
        volatility = np.sqrt(diagonal)
        normalization = np.outer(volatility, volatility)
        Corr = Sigma / normalization
        np.fill_diagonal(Corr, 1.0)
        Corr = 0.5 * (Corr + Corr.T)
        return Corr

    def marchenko_pastur_bounds(self, num_observations: int, num_assets: int) -> tuple[float, float]:
        """Compute the Marchenko-Pastur spectral support under unit variance.

        Parameters
        ----------
        num_observations:
            Number of return observations T.
        num_assets:
            Number of assets N.

        Returns
        -------
        tuple[float, float]
            Lower and upper Marchenko-Pastur eigenvalue bounds.
        """
        if num_observations <= num_assets:
            raise ValueError("Need more observations than assets for stable MP filtering.")
        q = float(num_assets) / float(num_observations)
        sqrt_q = np.sqrt(q)
        lambda_min = (1.0 - sqrt_q) ** 2
        lambda_max = (1.0 + sqrt_q) ** 2
        return float(lambda_min), float(lambda_max)

    def denoise(self, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Denoise a return matrix and reconstruct a cleaned covariance.

        Parameters
        ----------
        returns:
            Return matrix with shape (T, N).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            A tuple containing the cleaned covariance Sigma_clean, the cleaned
            correlation Corr_clean, and the cleaned eigenvalues.
        """
        returns = self._validate_returns(returns)
        T, N = returns.shape
        Sigma = self.compute_sample_covariance(returns)
        Corr = self.compute_correlation_matrix(Sigma)

        eigenvalues, eigenvectors = np.linalg.eigh(Corr)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        _, lambda_max = self.marchenko_pastur_bounds(T, N)
        signal_mask = eigenvalues > lambda_max
        cleaned_eigenvalues = eigenvalues.copy()

        if np.any(~signal_mask):
            noisy_eigenvalue_residual = float(np.mean(eigenvalues[~signal_mask]))
            noisy_eigenvalue_residual = max(noisy_eigenvalue_residual, self.clip_floor)
            cleaned_eigenvalues[~signal_mask] = noisy_eigenvalue_residual

        Corr_clean = eigenvectors @ np.diag(cleaned_eigenvalues) @ eigenvectors.T
        Corr_clean = 0.5 * (Corr_clean + Corr_clean.T)
        cleaned_diagonal = np.clip(np.diag(Corr_clean), self.clip_floor, None)
        Corr_clean = Corr_clean / np.outer(np.sqrt(cleaned_diagonal), np.sqrt(cleaned_diagonal))
        Corr_clean = 0.5 * (Corr_clean + Corr_clean.T)
        np.fill_diagonal(Corr_clean, 1.0)

        diagonal = np.clip(np.diag(Sigma), self.clip_floor, None)
        volatility = np.sqrt(diagonal)
        Sigma_clean = Corr_clean * np.outer(volatility, volatility)
        Sigma_clean = 0.5 * (Sigma_clean + Sigma_clean.T)
        Sigma_clean = Sigma_clean + self.ridge_epsilon * np.eye(N)
        return Sigma_clean, Corr_clean, cleaned_eigenvalues
