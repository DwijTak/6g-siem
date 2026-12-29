import torch
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper

from simulation.channel_models import apply_channel
from simulation.device import get_device
from simulation.jamming_injector import PILOT_SYMBOLS, inject_jamming


class OFDMSimulator:
    """Sionna 2.x OFDM signal generator with configurable channel and jamming."""

    def __init__(
        self,
        num_ofdm_symbols: int = 14,
        fft_size: int = 128,
        subcarrier_spacing: float = 30e3,
        cyclic_prefix_length: int = 6,
        num_bits_per_symbol: int = 4,
        pilot_symbols: tuple = PILOT_SYMBOLS,
        device: str | None = None,
    ):
        self.num_ofdm_symbols = num_ofdm_symbols
        self.fft_size = fft_size
        self.pilot_symbols = pilot_symbols
        self.device = device or get_device("cuda")

        self.rg = ResourceGrid(
            num_ofdm_symbols=num_ofdm_symbols,
            fft_size=fft_size,
            subcarrier_spacing=subcarrier_spacing,
            num_tx=1,
            num_streams_per_tx=1,
            cyclic_prefix_length=cyclic_prefix_length,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=list(pilot_symbols),
        )
        self.binary_source = BinarySource()
        self.mapper = Mapper("qam", num_bits_per_symbol)
        self.rg_mapper = ResourceGridMapper(self.rg)
        self.num_data_symbols = int(self.rg.num_data_symbols)
        self.num_bits_per_symbol = num_bits_per_symbol

    def generate_batch(
        self,
        batch_size: int = 1,
        snr_db: float = 10.0,
        jsr_db: float = 10.0,
        channel_type: str = "AWGN",
        attack_type: str = "CLEAN",
        rician_k_db: float = 6.0,
        nb_start: int = 40,
        nb_width: int = 16,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Return complex received OFDM grids of shape [batch_size, 14, 128]."""
        if seed is not None:
            torch.manual_seed(seed)

        num_bits = self.num_data_symbols * self.num_bits_per_symbol
        bits = self.binary_source([batch_size, 1, 1, num_bits])
        symbols = self.mapper(bits)
        tx_grid = self.rg_mapper(symbols).to(self.device)

        # Squeeze Tx/stream dimensions -> [batch_size, num_ofdm_symbols, fft_size]
        tx_grid_2d = tx_grid[:, 0, 0, :, :]
        rx_channel = apply_channel(
            tx_grid_2d,
            snr_db=snr_db,
            channel_type=channel_type,
            rician_k_db=rician_k_db,
        )
        rx_jammed = inject_jamming(
            rx_channel,
            attack_type=attack_type,
            jsr_db=jsr_db,
            nb_start=nb_start,
            nb_width=nb_width,
            pilot_symbols=self.pilot_symbols,
        )
        return rx_jammed
