"""Native two-domain continuation and frozen-exposure accounting smoke."""
import io

import pytest

pytest.importorskip("torchrl")


def test_sequential_native_smoke(tmp_path, monkeypatch):
    from bagi.experiments import gate_a_replay_competence as base
    from bagi.experiments.gate_a_sequential_replay import ARMS, restore, run_arm

    monkeypatch.setattr(base, "CAPACITY", 4)
    agent = base.NativeReplayRuntime("failure_weighted", 151)
    agent.block(0, 8, 151, 1)
    checkpoint = tmp_path / "initial"
    agent.checkpoint(checkpoint, restore=False)
    for arm in ARMS:
        candidate = base.NativeReplayRuntime("failure_weighted", 151)
        if arm != "fresh":
            restore(candidate, checkpoint)
        result = run_arm(
            candidate, arm, 0, 151, tmp_path, io.StringIO(), io.StringIO(),
            budget=16, interval=8, block=8, updates=1, eval_count=1,
        )
        assert result["exposure_actions"] == 16
        assert result["training_actions"] == (0 if arm == "frozen" else 16)
        assert result["optimizer_updates"] == (0 if arm == "frozen" else 2)
        assert result["evaluation_episodes"] == 6
        assert result["midpoint_digests"]
        if arm == "carry":
            assert all(result["final_replay_episodes"])
        if arm == "frozen":
            assert result["a_final"] == result["a_initial"]
            assert result["final_replay_episodes"] == result["initial_replay_episodes"]


def test_frozen_archive_digest(tmp_path, monkeypatch):
    import hashlib
    from zipfile import ZipFile

    from bagi.experiments import gate_a_sequential_replay as pilot

    archive = tmp_path / "input.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("navigation/summary.json", "{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        pilot.unpack_verified(archive, tmp_path / "bad")
    monkeypatch.setattr(pilot, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    destination = tmp_path / "good"
    pilot.unpack_verified(archive, destination)
    assert (destination / "navigation/summary.json").read_text() == "{}"
