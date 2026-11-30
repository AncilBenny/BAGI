"""Contracts for the read-only feature-outcome probe."""
import pytest

pytest.importorskip("torchrl")


def test_head_counterfactual():
    import torch

    from bagi.experiments.gate_a_feature_outcome_probe import head_metrics

    h = torch.tensor([[2., 1.], [1., 2.]])
    result = head_metrics(h, h, lambda x: x.flip(-1), lambda x: x)
    assert result["actual"]["teacher_agreement"] == 0.
    assert result["teacher_head_current_features"]["teacher_agreement"] == 1.
    assert result["current_head_teacher_features"]["teacher_agreement"] == 0.
    assert result["teacher"]["median_action_margin"] == 1.


def test_exact_state_equality():
    import torch

    from bagi.experiments.gate_a_feature_outcome_probe import equal_state

    a = {"x": [torch.tensor([1, 2]), (3,)]}
    b = {"x": [torch.tensor([1, 2]), (3,)]}
    assert equal_state(a, b)
    b["x"][0][0] = 0
    assert not equal_state(a, b)


def test_reject_wrong_artifact(tmp_path):
    from bagi.experiments.gate_a_feature_outcome_probe import unpack_feature

    path = tmp_path / "wrong.zip"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="digest mismatch"):
        unpack_feature(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
