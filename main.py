"""Operational script for the advanced portfolio optimization engine."""

from __future__ import annotations

import numpy as np

from src.denoiser import RMTDenoiser
from src.optimizer import RegimeBlackLittermanEngine


def generate_mock_returns(num_observations: int, num_assets: int, seed: int = 7) -> np.ndarray:
    """Generate a synthetic return stream with a mild factor structure.

    Parameters
    ----------
    num_observations:
        Number of historical observations T.
    num_assets:
        Number of assets N.
    seed:
        Random seed used for reproducibility.

    Returns
    -------
    np.ndarray
        Simulated return matrix with shape (T, N).
    """
    rng = np.random.default_rng(seed)
    factor_loadings = rng.normal(0.0, 0.35, size=(num_assets, 3))
    factor_cov = np.array(
        [
            [0.00035, 0.00008, 0.00005],
            [0.00008, 0.00028, 0.00004],
            [0.00005, 0.00004, 0.00022],
        ],
        dtype=float,
    )
    idiosyncratic_vol = rng.uniform(0.006, 0.014, size=num_assets)
    market_drift = rng.uniform(0.0002, 0.0006, size=num_assets)

    latent_factors = rng.multivariate_normal(np.zeros(3), factor_cov, size=num_observations)
    idiosyncratic_noise = rng.normal(0.0, idiosyncratic_vol, size=(num_observations, num_assets))
    returns = market_drift + latent_factors @ factor_loadings.T + idiosyncratic_noise
    return returns


def build_subjective_views(num_assets: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a compact set of subjective alpha views.

    Parameters
    ----------
    num_assets:
        Number of assets in the portfolio universe.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        The tuple (P, Q, view_confidences).
    """
    P = np.zeros((2, num_assets), dtype=float)
    P[0, 0] = 1.0
    P[0, 1] = -1.0
    P[1, 2] = 1.0
    if num_assets > 3:
        P[1, 3] = -1.0

    Q = np.array([0.0012, 0.0006], dtype=float)
    view_confidences = np.array([0.72, 0.66], dtype=float)
    return P, Q, view_confidences


def format_weight_report(asset_names: np.ndarray, weights: np.ndarray, regime: str, lambda_risk: float, tau: float) -> str:
    """Build a plain-text portfolio allocation report.

    Parameters
    ----------
    asset_names:
        Array of asset labels.
    weights:
        Optimal portfolio weights.
    regime:
        Regime label used in the optimization.
    lambda_risk:
        Regime-specific risk aversion.
    tau:
        Regime-specific uncertainty parameter.

    Returns
    -------
    str
        A human-readable text report.
    """
    lines = []
    lines.append("Advanced Portfolio Optimization Engine")
    lines.append(f"Regime: {regime}")
    lines.append(f"Lambda: {lambda_risk:.4f}")
    lines.append(f"Tau: {tau:.4f}")
    lines.append("")
    lines.append("Final Allocation")
    lines.append("-" * 44)
    for asset_name, weight in zip(asset_names, weights):
        lines.append(f"{asset_name:<12} {weight:>10.4%}")
    lines.append("-" * 44)
    lines.append(f"Total         {np.sum(weights):>10.4%}")
    return "\n".join(lines)


def main() -> None:
    """Run the end-to-end denoising and Black-Litterman pipeline."""
    asset_names = np.array(["EQUITY_A", "EQUITY_B", "BOND_A", "BOND_B", "GOLD_A", "COMMOD_A"], dtype=str)
    num_assets = asset_names.size
    num_observations = 504
    regime = "BEAR_CRASH"

    returns = generate_mock_returns(num_observations=num_observations, num_assets=num_assets)

    denoiser = RMTDenoiser(ridge_epsilon=1e-8)
    Sigma_clean, _, _ = denoiser.denoise(returns)

    market_cap_proxy = np.array([18.0, 16.0, 14.0, 12.0, 10.0, 8.0], dtype=float)
    w_mkt = market_cap_proxy / np.sum(market_cap_proxy)

    P, Q, view_confidences = build_subjective_views(num_assets)

    engine = RegimeBlackLittermanEngine(weight_cap=0.35, ridge_epsilon=1e-8)
    weights, mu_BL, Pi, lambda_risk, tau = engine.optimize(
        Sigma=Sigma_clean,
        w_mkt=w_mkt,
        P=P,
        Q=Q,
        view_confidences=view_confidences,
        regime=regime,
    )

    report = format_weight_report(asset_names, weights, regime, lambda_risk, tau)
    print(report)
    print("")
    print("Posterior Expected Returns")
    print("-" * 44)
    for asset_name, posterior_return, implied_return in zip(asset_names, mu_BL, Pi):
        print(f"{asset_name:<12} mu_BL={posterior_return:>10.6f}  Pi={implied_return:>10.6f}")


if __name__ == "__main__":
    main()
