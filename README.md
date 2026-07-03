# Robust Engine

An advanced portfolio optimization engine that combines:

1. Marchenko-Pastur denoising for covariance matrix cleaning.
2. A multi-regime Black-Litterman allocator with regime-aware risk aversion and uncertainty scaling.

## Repository Layout

- `src/denoiser.py` contains `RMTDenoiser`.
- `src/optimizer.py` contains `RegimeBlackLittermanEngine`.
- `main.py` runs a mock end-to-end portfolio allocation example.
- `requirements.txt` pins the numerical stack.

## Quick Start

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the demonstration script:

```bash
python main.py
```

## Method Summary

The workflow is:

1. Generate or ingest historical returns.
2. Denoise the sample covariance with Random Matrix Theory.
3. Infer implied equilibrium returns from market weights.
4. Blend equilibrium returns with subjective views using Black-Litterman.
5. Solve a long-only, fully invested quadratic program with asset weight caps.

## Notes

- The implementation is dynamically sized for any asset universe dimension.
- Numerical stabilization is handled with tiny ridge adjustments where needed.
