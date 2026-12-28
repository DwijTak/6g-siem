import numpy as np
import torch
import matplotlib.pyplot as plt
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper, ResourceGridDemapper
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.channel import AWGN
from sionna.phy.utils import ebnodb2no

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Running 6G SIEM Pipeline on: {device}")

torch.manual_seed(42)
np.random.seed(42)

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

pilot_slots = list(rg._pilot_ofdm_symbol_indices)
data_slots = [i for i in range(14) if i not in pilot_slots]
num_bits_per_symbol = 4
num_bits = rg.num_data_symbols * num_bits_per_symbol

binary_source = BinarySource(device=device)
mapper = Mapper("qam", num_bits_per_symbol, device=device)
rg_mapper = ResourceGridMapper(rg, device=device)
channel = AWGN(device=device)
sm = StreamManagement(np.array([[1]]), 1)
rg_demapper = ResourceGridDemapper(rg, sm, device=device)
demapper = Demapper("app", "qam", num_bits_per_symbol, device=device)

LABEL_NAMES = ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"]

def generate_random_dataset(num_frames=400):
    y_list, bits_list, no_list, labels = [], [], [], []
    for _ in range(num_frames):
        label = int(np.random.randint(0, 4))
        ebno_db = float(np.random.uniform(4.0, 14.0))
        jsr_db = float(np.random.uniform(5.0, 15.0))

        bits = binary_source([1, 1, 1, num_bits])
        symbols = mapper(bits)
        x_grid = rg_mapper(symbols)
        no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate=1.0)
        y_clean = channel(x_grid, no)

        sig_power = torch.mean(torch.abs(y_clean) ** 2)
        jam_power = sig_power * (10.0 ** (jsr_db / 10.0))
        std = torch.sqrt(jam_power / 2.0)
        noise = torch.complex(
            torch.randn_like(y_clean.real) * std,
            torch.randn_like(y_clean.imag) * std
        )

        mask = torch.zeros_like(y_clean.real)
        if label == 1:
            mask[:, :, :, :, :] = 1.0
        elif label == 2:
            for idx in pilot_slots:
                mask[:, :, :, idx, :] = 1.0
        elif label == 3:
            start = int(np.random.randint(0, 128 - 16))
            mask[:, :, :, :, start:start + 16] = 1.0

        y_list.append(y_clean + noise * mask)
        bits_list.append(bits)
        no_list.append(float(no))
        labels.append(label)

    return y_list, bits_list, no_list, np.array(labels)

def siem_detect(y_grid, no_val):
    power = torch.abs(y_grid) ** 2
    subcarrier_power = power.mean(dim=(0, 1, 2, 3))
    sc_median = torch.median(subcarrier_power)

    jammed_sc = subcarrier_power > (3.0 * sc_median)
    num_jammed_sc = int(jammed_sc.sum().item())

    pilot_power = power[:, :, :, pilot_slots, :].mean()
    data_power = power[:, :, :, data_slots, :].mean()
    pilot_ratio = float((pilot_power / (data_power + 1e-8)).item())

    expected_power = 1.0 + no_val
    global_ratio = float((sc_median / (expected_power + 1e-8)).item())

    if pilot_ratio > 2.5:
        return 2, jammed_sc, subcarrier_power
    elif 1 <= num_jammed_sc <= 48:
        return 3, jammed_sc, subcarrier_power
    elif global_ratio > 2.5:
        return 1, jammed_sc, subcarrier_power
    else:
        return 0, jammed_sc, subcarrier_power

def apply_llr_erasure(y_grid, no_val, jammed_sc):
    y_clean_grid = y_grid.clone()
    if jammed_sc.any():
        y_clean_grid[:, :, :, :, jammed_sc] = 0.0
    y_symbols = rg_demapper(y_clean_grid)
    llr = demapper(y_symbols, no_val)
    if jammed_sc.any():
        mask_grid = jammed_sc.view(1, 1, 1, 1, 128).expand(1, 1, 1, 14, 128).float()
        erased_mask = rg_demapper(mask_grid) > 0.5
        erased_bits = erased_mask.repeat_interleave(num_bits_per_symbol, dim=-1)
        llr = torch.where(erased_bits, torch.zeros_like(llr), llr)
    return llr

y_list, bits_list, no_list, true_labels = generate_random_dataset(num_frames=400)
pred_labels = []
cm = np.zeros((4, 4), dtype=int)
example_nb_power = None

print("\n--- Sample SIEM Security Logs (First 10 Frames) ---")
for i in range(len(y_list)):
    pred, jammed_sc, sc_power = siem_detect(y_list[i], no_list[i])
    pred_labels.append(pred)
    cm[true_labels[i], pred] += 1

    if pred == 3:
        _ = apply_llr_erasure(y_list[i], no_list[i], jammed_sc)
        action = f"LLR_ERASURE ({int(jammed_sc.sum().item())} lanes)"
    elif pred == 2:
        action = "FLAG_CHANNEL_EST"
    elif pred == 1:
        action = "WIDEBAND_ALERT"
    else:
        action = "NONE"

    if i < 10:
        print(f"FRAME {i:03d} | ALERT: {LABEL_NAMES[pred]:<10} | ACTION: {action}")

    if true_labels[i] == 3 and example_nb_power is None:
        example_nb_power = sc_power.detach().cpu().numpy()

pred_labels = np.array(pred_labels)
accuracy = (pred_labels == true_labels).mean() * 100.0

print(f"\n=== 6G SIEM Random Dataset Evaluation (400 Frames) ===")
print(f"Overall Detection Accuracy: {accuracy:.2f}%\n")
print("Confusion Matrix (Rows = True, Cols = Predicted):")
print("True \\ Pred  " + "  ".join(f"{name:>10}" for name in LABEL_NAMES))
for r, name in enumerate(LABEL_NAMES):
    print(f"{name:>11}  " + "  ".join(f"{cm[r, c]:>10d}" for c in range(4)))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks(range(4))
axes[0].set_yticks(range(4))
axes[0].set_xticklabels(LABEL_NAMES, rotation=20)
axes[0].set_yticklabels(LABEL_NAMES)
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")
axes[0].set_title(f"SIEM Confusion Matrix (Acc: {accuracy:.1f}%)")
for r in range(4):
    for c in range(4):
        color = "white" if cm[r, c] > cm.max() / 2 else "black"
        axes[0].text(c, r, str(cm[r, c]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

if example_nb_power is not None:
    axes[1].plot(example_nb_power, linewidth=2, color="crimson", label="Received Subcarrier Power")
    med = np.median(example_nb_power)
    axes[1].axhline(3.0 * med, color="navy", linestyle="--", linewidth=1.5, label="3x Median Threshold")
    axes[1].set_xlabel("Subcarrier Index (0 - 127)")
    axes[1].set_ylabel("Average Power |y|^2")
    axes[1].set_title("Blind Narrowband Detection (Random Frame)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("siem_dashboard.png", dpi=150)
print("\nSaved dashboard to siem_dashboard.png")
