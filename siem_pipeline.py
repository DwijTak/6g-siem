import numpy as np
import torch
from sionna.phy.channel import AWGN
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper

NUM_OFDM_SYMBOLS = 14
FFT_SIZE = 128
SCS_HZ = 30e3
BITS_PER_SYMBOL = 4  # 16-QAM
PILOT_INDICES = [2, 11]
ATTACK_TYPES = ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"]


class SionnaSIEMEngine:
    def __init__(self, device: str | None = None):
        # Sionna 2.x expects "cuda:0" rather than bare "cuda"
        if device is not None:
            self.device = device
        else:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        try:
            self._init_modules(self.device)
        except Exception:
            self.device = "cpu"
            self._init_modules(self.device)

    def _init_modules(self, device: str):
        self.rg = ResourceGrid(
            num_ofdm_symbols=NUM_OFDM_SYMBOLS,
            fft_size=FFT_SIZE,
            subcarrier_spacing=SCS_HZ,
            num_tx=1,
            num_streams_per_tx=1,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=PILOT_INDICES,
            device=device,
        )
        self.binary_source = BinarySource(device=device)
        self.mapper = Mapper("qam", BITS_PER_SYMBOL, device=device)
        self.rg_mapper = ResourceGridMapper(self.rg, device=device)
        self.awgn = AWGN(device=device)

    def _complex_noise(self, shape, power: float, generator: torch.Generator) -> torch.Tensor:
        std = float(np.sqrt(max(power, 0.0) / 2.0))
        re = torch.randn(shape, generator=generator, device=self.device) * std
        im = torch.randn(shape, generator=generator, device=self.device) * std
        return torch.complex(re, im)

    def _classify_frame(
        self,
        power_np: np.ndarray,
        spike_mult: float,
        pilot_thr: float,
        global_thr: float,
    ) -> dict:
        sc_power = power_np.mean(axis=0)
        median_sc = max(float(np.median(sc_power)), 1e-6)
        threshold = float(spike_mult) * median_sc
        flagged_lanes = np.where(sc_power > threshold)[0].tolist()

        data_mask = np.ones(NUM_OFDM_SYMBOLS, dtype=bool)
        data_mask[PILOT_INDICES] = False
        pilot_pwr = float(power_np[PILOT_INDICES, :].mean())
        data_pwr = max(float(power_np[data_mask, :].mean()), 1e-6)
        p_d_ratio = pilot_pwr / data_pwr
        global_pwr = float(power_np.mean())

        if p_d_ratio > pilot_thr:
            detected = "PILOT"
        elif len(flagged_lanes) >= 3:
            detected = "NARROWBAND"
        elif global_pwr > global_thr:
            detected = "BARRAGE"
        else:
            detected = "CLEAN"

        return {
            "detected": detected,
            "global_pwr": round(global_pwr, 3),
            "pilot_data_ratio": round(p_d_ratio, 3),
            "median_sc_pwr": round(median_sc, 3),
            "threshold": round(threshold, 3),
            "flagged_lanes": flagged_lanes,
            "sc_power": sc_power,
        }

    def generate_batch(
        self,
        attack_type: str,
        batch_size: int,
        snr_db: float,
        jsr_db: float,
        nb_width: int,
        seed: int,
    ) -> np.ndarray:
        torch.manual_seed(int(seed))
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(int(seed))
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        num_bits = int(self.rg.num_data_symbols * BITS_PER_SYMBOL)
        bits = self.binary_source([batch_size, 1, 1, num_bits])
        symbols = self.mapper(bits)
        tx_grid = self.rg_mapper(symbols)

        no = torch.tensor(10.0 ** (-float(snr_db) / 10.0), dtype=torch.float32, device=self.device)
        rx_grid = self.awgn(tx_grid, no)

        jam_power = 10.0 ** (float(jsr_db) / 10.0)
        if attack_type == "BARRAGE":
            rx_grid = rx_grid + self._complex_noise(rx_grid.shape, jam_power, gen)
        elif attack_type == "PILOT":
            pilot_noise = self._complex_noise(
                (batch_size, 1, 1, len(PILOT_INDICES), FFT_SIZE), jam_power * 1.5, gen
            )
            rx_grid = rx_grid.clone()
            rx_grid[:, :, :, PILOT_INDICES, :] = rx_grid[:, :, :, PILOT_INDICES, :] + pilot_noise
        elif attack_type == "NARROWBAND":
            w = max(4, min(int(nb_width), FFT_SIZE - 20))
            start = int(torch.randint(10, FFT_SIZE - w - 10, (1,), generator=gen, device=self.device).item())
            nb_noise = self._complex_noise((batch_size, 1, 1, NUM_OFDM_SYMBOLS, w), jam_power * 2.0, gen)
            rx_grid = rx_grid.clone()
            rx_grid[:, :, :, :, start : start + w] = rx_grid[:, :, :, :, start : start + w] + nb_noise

        power_grid = torch.abs(rx_grid[:, 0, 0]) ** 2  # [B, 14, 128]
        return power_grid.detach().cpu().numpy()

    def generate_and_detect(
        self,
        attack_type: str = "CLEAN",
        snr_db: float = 10.0,
        jsr_db: float = 10.0,
        nb_width: int = 16,
        seed: int = 42,
        spike_mult: float = 3.0,
        pilot_thr: float = 2.2,
        global_thr: float = 1.8,
    ) -> dict:
        power_np = self.generate_batch(
            attack_type=attack_type,
            batch_size=1,
            snr_db=snr_db,
            jsr_db=jsr_db,
            nb_width=nb_width,
            seed=seed,
        )[0]
        metrics = self._classify_frame(power_np, spike_mult, pilot_thr, global_thr)
        return {
            "device": self.device,
            "ground_truth": attack_type,
            "snr_db": snr_db,
            "jsr_db": jsr_db,
            "power_grid": power_np,
            **metrics,
        }

    def run_benchmark(
        self,
        frames_per_class: int = 25,
        snr_db: float = 10.0,
        jsr_db: float = 10.0,
        nb_width: int = 16,
        seed: int = 42,
        spike_mult: float = 3.0,
        pilot_thr: float = 2.2,
        global_thr: float = 1.8,
    ) -> dict:
        tp = fp = tn = fn = correct = 0
        total = frames_per_class * len(ATTACK_TYPES)

        for idx, gt in enumerate(ATTACK_TYPES):
            batch_pwr = self.generate_batch(
                attack_type=gt,
                batch_size=frames_per_class,
                snr_db=snr_db,
                jsr_db=jsr_db,
                nb_width=nb_width,
                seed=seed + idx * 1000,
            )
            for frame in batch_pwr:
                pred = self._classify_frame(frame, spike_mult, pilot_thr, global_thr)["detected"]
                if pred == gt:
                    correct += 1
                if gt == "CLEAN" and pred == "CLEAN":
                    tn += 1
                elif gt == "CLEAN" and pred != "CLEAN":
                    fp += 1
                elif gt != "CLEAN" and pred == gt:
                    tp += 1
                else:
                    fn += 1

        return {
            "frames": total,
            "accuracy": (correct / max(total, 1)) * 100.0,
            "tpr": (tp / max(tp + fn, 1)) * 100.0,
            "fpr": (fp / max(tn + fp, 1)) * 100.0,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }


if __name__ == "__main__":
    engine = SionnaSIEMEngine()
    print(f"Running Sionna SIEM benchmark on device: {engine.device}")
    stats = engine.run_benchmark(frames_per_class=25, snr_db=10.0, jsr_db=10.0)
    print(
        f"Frames: {stats['frames']} | Accuracy: {stats['accuracy']:.1f}% | "
        f"TPR: {stats['tpr']:.1f}% | FPR: {stats['fpr']:.1f}% | "
        f"TP={stats['tp']} FP={stats['fp']} TN={stats['tn']} FN={stats['fn']}"
    )
