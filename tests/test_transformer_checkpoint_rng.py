"""Regression tests for checkpoint RNG restoration across mapped devices."""

from __future__ import annotations

import json
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from cfip.models.transformer import _load_checkpoint, _save_checkpoint  # noqa: E402


class _DeviceMappedState:
    """Represent a tensor that torch.load mapped to a non-CPU device."""

    def __init__(self, tensor: Any) -> None:
        self.tensor = tensor

    def cpu(self) -> Any:
        return self.tensor


def test_checkpoint_rng_states_are_moved_to_cpu_before_restore(tmp_path, monkeypatch) -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    loader_generator = torch.Generator().manual_seed(17)
    _save_checkpoint(
        torch,
        output_dir=tmp_path,
        epoch=0,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_macro_f1=0.5,
        best_epoch=0,
        patience_used=0,
        history=[],
        elapsed_seconds=1.0,
        loader_generator=loader_generator,
    )
    pointer = tmp_path / "checkpoints" / "latest_checkpoint.json"
    checkpoint = tmp_path / "checkpoints" / json.loads(pointer.read_text())["checkpoint"]
    saved_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expected_loader_state = saved_state["loader_generator_state"]
    expected_torch_state = saved_state["torch_rng_state"]
    saved_state["loader_generator_state"] = _DeviceMappedState(expected_loader_state)
    saved_state["torch_rng_state"] = _DeviceMappedState(expected_torch_state)
    saved_state["cuda_rng_state_all"] = [_DeviceMappedState(torch.get_rng_state())]

    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: saved_state)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cuda_states: list[Any] = []
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: cuda_states.extend(states))

    restored_generator = torch.Generator()
    _load_checkpoint(
        torch,
        output_dir=tmp_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loader_generator=restored_generator,
        device=torch.device("cpu"),
    )

    assert torch.equal(restored_generator.get_state(), expected_loader_state)
    assert len(cuda_states) == 1
    assert cuda_states[0].device.type == "cpu"
