import base64

import numpy as np
import pytest
import torch

from bagi.agents.amago_episode_bridge import WIDTH
from bagi.agents.amago_live_worker import fingerprint, from_wire, numpy_rng, restore_numpy_rng


def test_numeric_observation_wire():
    obs = np.linspace(-1, 1, WIDTH, dtype=np.float32)
    encoded = base64.b64encode(obs.astype('<f4').tobytes()).decode('ascii')
    np.testing.assert_array_equal(from_wire(encoded), obs)
    with pytest.raises(ValueError):
        from_wire(base64.b64encode(b'x').decode('ascii'))


def test_state_fingerprint_stable_and_sensitive():
    a = {'x': torch.arange(4), 'y': (1, [b'abc', 3.5])}
    b = {'y': (1, [b'abc', 3.5]), 'x': torch.arange(4)}
    assert fingerprint(a) == fingerprint(b)
    b['x'][0] += 1
    assert fingerprint(a) != fingerprint(b)


def test_numpy_rng_roundtrip():
    before = numpy_rng()
    try:
        np.random.seed(151)
        state = numpy_rng()
        expected = np.random.random(6)
        restore_numpy_rng(state)
        np.testing.assert_array_equal(np.random.random(6), expected)
    finally:
        restore_numpy_rng(before)
