import pytest
from simulation.signal_simulator import OFDMSimulator
from simulation.jamming_injector import inject_jamming


def test_simulator_output_shape():
    sim = OFDMSimulator()
    grid = sim.generate_batch(batch_size=2, channel_type="AWGN", attack_type="CLEAN", seed=42)
    assert grid.shape == (2, 14, 128)


@pytest.mark.parametrize("channel", ["AWGN", "RAYLEIGH", "RICIAN"])
def test_channel_models(channel):
    sim = OFDMSimulator()
    grid = sim.generate_batch(batch_size=1, channel_type=channel, attack_type="CLEAN", seed=42)
    assert float((grid.abs() ** 2).mean()) > 0.0


@pytest.mark.parametrize("attack", ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"])
def test_jamming_increases_power(attack):
    sim = OFDMSimulator()
    clean = sim.generate_batch(batch_size=2, channel_type="AWGN", attack_type="CLEAN", seed=42)
    jammed = inject_jamming(clean, attack_type=attack, jsr_db=10.0)
    clean_pwr = float((clean.abs() ** 2).mean())
    jammed_pwr = float((jammed.abs() ** 2).mean())
    if attack == "CLEAN":
        assert abs(jammed_pwr - clean_pwr) < 1e-6
    else:
        assert jammed_pwr > clean_pwr
