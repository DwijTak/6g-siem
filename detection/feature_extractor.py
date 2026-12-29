import numpy as np
import torch

from simulation.jamming_injector import PILOT_SYMBOLS

FEATURE_NAMES = [
    "global_mean_power",
    "global_std_power",
    "pilot_data_ratio",
    "median_sc_power",
    "max_to_median_ratio",
    "sc_power_variance",
    "flagged_sc_ratio",
]


def extract_features(
    rx_grid: torch.Tensor | np.ndarray,
    pilot_symbols: tuple = PILOT_SYMBOLS,
    spike_mult: float = 3.0,
) -> dict[str, float]:
    """Extract blind, observable power-domain features from a single 2D OFDM grid.

    Expects shape [num_ofdm_symbols, num_subcarriers] (e.g., [14, 128]).
    Never accesses ground-truth labels, SNR, or JSR.
    """
    if isinstance(rx_grid, torch.Tensor):
        power = (rx_grid.abs() ** 2).detach().cpu().numpy().astype(np.float64)
    else:
        power = (np.abs(rx_grid) ** 2).astype(np.float64)

    if power.ndim != 2:
        raise ValueError(f"Expected a 2D grid [symbols, subcarriers], got shape {power.shape}")

    num_symbols, num_sc = power.shape
    pilot_mask = np.zeros(num_symbols, dtype=bool)
    for sym in pilot_symbols:
        pilot_mask[sym] = True

    pilot_power = float(power[pilot_mask, :].mean())
    data_power = float(power[~pilot_mask, :].mean())
    eps = 1e-9

    # Mean power per subcarrier (collapses the 14 symbols into 128 frequency lanes)
    sc_mean = power.mean(axis=0)
    median_sc = float(np.median(sc_mean))
    max_sc = float(sc_mean.max())
    flagged_count = int(np.sum(sc_mean > spike_mult * (median_sc + eps)))

    return {
        "global_mean_power": float(power.mean()),
        "global_std_power": float(power.std()),
        "pilot_data_ratio": float(pilot_power / (data_power + eps)),
        "median_sc_power": median_sc,
        "max_to_median_ratio": float(max_sc / (median_sc + eps)),
        "sc_power_variance": float(sc_mean.var()),
        "flagged_sc_ratio": float(flagged_count / num_sc),
    }


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert a feature dict into an ordered 1D numpy array for ML models."""
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)
