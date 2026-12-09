from pathlib import Path

import torch

from fl_server.src.core.enums import RoundState
from fl_server.src.domain.models import RoundMetrics
from fl_server.src.storage import ModelRegistry


def test_seeds_round_zero_then_restores_the_committed_round(tmp_path: Path) -> None:
    seed = Path(__file__).resolve().parents[1] / "assets" / "initial_model.pt"
    registry = ModelRegistry(tmp_path, initial_weights_path=seed)
    registry.initialize_if_empty()

    assert (tmp_path / "history" / "global_r0000.pt").read_bytes() == seed.read_bytes()
    assert (tmp_path / "global_latest.pt").read_bytes() == seed.read_bytes()

    weights = registry.deserialize_weights(seed.read_bytes())
    updated = {name: torch.zeros_like(tensor) for name, tensor in weights.items()}
    registry.commit_new_global_model(updated, 1, RoundMetrics("1", RoundState.COMMITTED, 1))

    restarted = ModelRegistry(tmp_path, initial_weights_path=tmp_path / "missing_seed.pt")
    restarted.initialize_if_empty()
    round_id, version, payload = restarted.get_latest_weights_bytes()
    restored = restarted.deserialize_weights(payload)

    assert (round_id, version) == (1, "fl-r0001")
    assert all(torch.equal(restored[name], tensor) for name, tensor in updated.items())
    assert (tmp_path / "history" / "global_r0000.pt").read_bytes() == seed.read_bytes()
