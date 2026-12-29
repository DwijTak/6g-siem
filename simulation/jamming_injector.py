import torch
from simulation.channel_models import complex_noise

PILOT_SYMBOLS = (2, 11)


def inject_jamming(
    rx_grid: torch.Tensor,
    attack_type: str = "CLEAN",
    jsr_db: float = 10.0,
    nb_start: int = 40,
    nb_width: int = 16,
    pilot_symbols: tuple = PILOT_SYMBOLS,
) -> torch.Tensor:
    """Inject RF jamming onto a received complex OFDM grid.

    Expects shape [..., num_ofdm_symbols, num_subcarriers].
    """
    attack = attack_type.upper()
    if attack == "CLEAN":
        return rx_grid

    jam_power = 10.0 ** (jsr_db / 10.0)
    out = rx_grid.clone()
    device = out.device
    dtype = out.dtype

    if attack == "BARRAGE":
        jam = complex_noise(out.shape, power=jam_power, device=device, dtype=dtype)
        return out + jam

    if attack == "PILOT":
        for sym in pilot_symbols:
            slice_shape = out[..., sym, :].shape
            jam = complex_noise(slice_shape, power=jam_power, device=device, dtype=dtype)
            out[..., sym, :] = out[..., sym, :] + jam
        return out

    if attack == "NARROWBAND":
        num_sc = out.shape[-1]
        end = min(nb_start + nb_width, num_sc)
        if nb_start < 0 or nb_start >= num_sc or nb_width <= 0:
            raise ValueError(f"Invalid narrowband range: start={nb_start}, width={nb_width}, num_sc={num_sc}")
        slice_shape = out[..., :, nb_start:end].shape
        jam = complex_noise(slice_shape, power=jam_power, device=device, dtype=dtype)
        out[..., :, nb_start:end] = out[..., :, nb_start:end] + jam
        return out

    raise ValueError(f"Unsupported attack_type '{attack_type}'. Use CLEAN, BARRAGE, PILOT, or NARROWBAND.")
