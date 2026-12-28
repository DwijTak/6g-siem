import numpy as np
import torch
import matplotlib.pyplot as plt
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper, ResourceGridDemapper
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.channel import AWGN
from sionna.phy.utils import ebnodb2no, compute_ber

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

rg = ResourceGrid(
    num_ofdm_symbols=14,
    fft_size=128,
    subcarrier_spacing=30e3,
    num_tx=1,
    num_streams_per_tx=1,
    cyclic_prefix_length=6,
    pilot_pattern="kronecker",
    pilot_ofdm_symbol_indices=[2, 11]
)

batch_size = 64
num_bits_per_symbol = 4
num_bits = rg.num_data_symbols * num_bits_per_symbol

binary_source = BinarySource(device=device)
mapper = Mapper("qam", num_bits_per_symbol, device=device)
rg_mapper = ResourceGridMapper(rg, device=device)
channel = AWGN(device=device)
sm = StreamManagement(np.array([[1]]), 1)
rg_demapper = ResourceGridDemapper(rg, sm, device=device)
demapper = Demapper("app", "qam", num_bits_per_symbol, device=device)

ebno_dbs = np.arange(0, 16, 2, dtype=np.float32)
bers = []

for ebno_db in ebno_dbs:
    bits = binary_source([batch_size, 1, 1, num_bits])
    symbols = mapper(bits)
    x_grid = rg_mapper(symbols)

    no = ebnodb2no(float(ebno_db), num_bits_per_symbol, coderate=1.0)
    y_grid = channel(x_grid, no)

    y_symbols = rg_demapper(y_grid)
    llr = demapper(y_symbols, no)

    bits_hat = (llr > 0).to(bits.dtype)
    ber = compute_ber(bits, bits_hat).item()
    bers.append(ber)
    print(f"Eb/N0: {ebno_db:4.1f} dB | BER: {ber:.6f}")

plt.figure(figsize=(8, 5))
plt.semilogy(ebno_dbs, bers, marker="o", linewidth=2, label="Clean AWGN (16-QAM)")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("6G OFDM Baseline: BER vs. SNR (RTX 4060)")
plt.legend()
plt.tight_layout()
plt.savefig("baseline_ber.png", dpi=150)
print("\nSaved plot to baseline_ber.png")
