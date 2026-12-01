import hashlib
import json
from types import SimpleNamespace

import pytest
from anchor_reference import capture_early, reference_choice, validate_reference


def test_capture_only_first_qualified_monitor():
    assert not capture_early(0, 1, 8, 32)
    assert capture_early(8, .9, 8, 32)
    assert not capture_early(8, .8999, 8, 32)
    assert not capture_early(16, 1, 8, 32)
    assert capture_early(8, 0, 8, 32, smoke=True)


def test_selection_fails_closed(tmp_path):
    mid = tmp_path / 'midpoint.pt'
    assert reference_choice(mid, qualified=True) == (mid, None)
    early = tmp_path / 'early.pt'
    early.write_bytes(b'checkpoint')
    with pytest.raises(ValueError, match='incomplete'):
        reference_choice(mid, qualified=True)
    record = {'sha256': hashlib.sha256(b'checkpoint').hexdigest()}
    (tmp_path / 'early-reference.json').write_text(json.dumps(record))
    assert reference_choice(mid, qualified=True) == (early, record)
    with pytest.raises(ValueError, match='unexpected'):
        reference_choice(mid, qualified=False)
    early.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='digest'):
        reference_choice(mid, qualified=True)


def test_early_state_compatibility(monkeypatch):
    monkeypatch.setenv('GITHUB_SHA', 'source')
    learner = SimpleNamespace(seed=151, profile='competence-v1', versions={'torch':'pinned'}, updates=4096)
    state = {'format': 'amago-live-rehearsal-v1', 'source': 'source', 'seed': 151,
             'profile': 'competence-v1', 'versions': learner.versions, 'updates': 2048,
             'target_updates': 2048, 'training_digest': 'fingerprint'}
    record = {'status': {'updates': 2048, 'training_digest': 'fingerprint'}}
    validate_reference(state, learner, record)
    for key, value in [('source','wrong'),('seed',157),('updates',4096),('target_updates',2047),('training_digest','wrong')]:
        with pytest.raises(ValueError, match='incompatible'):
            validate_reference({**state, key:value}, learner, record)
