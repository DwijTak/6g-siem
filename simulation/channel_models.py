import math
import torch


def complex_noise(shape, power: float, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Generate zero-mean complex Gaussian noise with total power = E[|n|^2]."""
    std = math.sqrt(power / 2.0)
    re = torch.randn(shape, device=device, dtype=torch.float32) * std
    im = torch.randn(shape, device=device, dtype=torch.float32) * std
    return torch.complex(re, im).to(dtype)


def apply_channel(
    tx_grid: torch.Tensor,
    snr_db: float = 10.0,
    channel_type: str = "AWGN",
    rician_k_db: float = 6.0,
) -> torch.Tensor:
    """Pass a transmitted OFDM resource grid through AWGN, Rayleigh, or Rician fading.

    Formula: y = H * x + n
      - AWGN:     H = 1
      - Rayleigh: H ~ CN(0, 1)  (no direct Line-of-Sight)
      - Rician:   H = sqrt(K/(K+1)) * 1 + sqrt(1/(K+1)) * CN(0, 1)  (direct LoS + scatter)
    """
    channel = channel_type.upper()
    device = tx_grid.device
    dtype = tx_grid.dtype
    shape = tx_grid.shape

    if channel == "AWGN":
        fading = tx_grid
    elif channel == "RAYLEIGH":
        h = complex_noise(shape, power=1.0, device=device, dtype=dtype)
        fading = h * tx_grid
    elif channel == "RICIAN":
        k_linear = 10.0 ** (rician_k_db / 10.0)
        los_weight = math.sqrt(k_linear / (k_linear + 1.0))
        nlos_weight = math.sqrt(1.0 / (k_linear + 1.0))
        h_nlos = complex_noise(shape, power=1.0, device=device, dtype=dtype)
        h = los_weight + nlos_weight * h_nlos
        fading = h * tx_grid
    else:
        raise ValueError(f"Unsupported channel_type '{channel_type}'. Use AWGN, RAYLEIGH, or RICIAN.")

    noise_power = 10.0 ** (-snr_db / 10.0)
    noise = complex_noise(shape, power=noise_power, device=device, dtype=dtype)
    return fading + noise
