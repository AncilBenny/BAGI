import dataclasses
import hashlib

import numpy as np
import pytest

from bagi.agents.amago_episode_bridge import (
    ACTIONS,
    HEADER,
    LEGAL,
    WIDTH,
    Episode,
    amago_fields,
    decode,
    encode,
)


def episode(domain=1, terminated=False, truncated=True):
    obs = np.random.default_rng(151).standard_normal((3, WIDTH)).astype(np.float32)
    return Episode(domain, obs, np.array([0, LEGAL[domain]-1], dtype=np.int64),
                   np.array([0.25, 1.0], dtype=np.float32),
                   np.array([False, terminated]), np.array([False, truncated]))


@pytest.mark.parametrize('domain', [0, 1])
@pytest.mark.parametrize('terminated,truncated', [(True, False), (False, True), (True, True)])
def test_roundtrip_and_fields(domain, terminated, truncated):
    original = episode(domain, terminated, truncated)
    packet = encode(original)
    result = decode(packet)
    assert encode(result) == packet
    assert result.domain == domain
    for key in ('observations', 'actions', 'rewards', 'terminated', 'truncated'):
        np.testing.assert_array_equal(getattr(original, key), getattr(result, key))
    fields = amago_fields(result)
    assert set(fields) == {'obs', 'actions', 'rews', 'dones', 'time_idxs', 'rl2s'}
    np.testing.assert_array_equal(fields['obs']['observation'], original.observations)
    assert fields['obs']['action_mask'].shape == (3, ACTIONS)
    assert np.all(fields['obs']['action_mask'].sum(-1) == LEGAL[domain])
    np.testing.assert_array_equal(fields['actions'].argmax(-1), original.actions)
    np.testing.assert_array_equal(fields['rl2s'][1:, 1:], fields['actions'])
    np.testing.assert_array_equal(fields['rl2s'][1:, :1], fields['rews'])
    assert fields['dones'][-1, 0] == terminated
    assert not fields['rl2s'][0].any()


@pytest.mark.parametrize('change', ['illegal', 'nonfinite', 'early', 'noend', 'shape', 'dtype'])
def test_invalid_episode(change):
    ep = episode()
    changes = {'illegal': {'actions': np.array([0, 2])},
               'nonfinite': {'rewards': np.array([np.nan, 1], dtype=np.float32)},
               'early': {'terminated': np.array([True, False])},
               'noend': {'truncated': np.array([False, False])},
               'shape': {'observations': ep.observations[:, :-1]},
               'dtype': {'actions': ep.actions.astype(np.float32)}}
    with pytest.raises(ValueError):
        encode(dataclasses.replace(ep, **changes[change]))


@pytest.mark.parametrize('change', ['digest', 'trailing', 'short', 'version', 'illegal', 'flags'])
def test_invalid_packet(change):
    packet = encode(episode())
    body = bytearray(packet[:-32])
    if change == 'digest':
        altered = packet[:-1] + bytes([packet[-1] ^ 1])
    elif change == 'trailing':
        altered = packet + b'x'
    elif change == 'short':
        altered = packet[:-1]
    else:
        if change == 'version':
            body[0] ^= 1
        elif change == 'illegal':
            body[HEADER.size + 3 * WIDTH * 4] = 6
        else:
            body[-1] = 3
        altered = bytes(body) + hashlib.sha256(body).digest()
    with pytest.raises(ValueError):
        decode(altered)


def test_encoder_information_match_preserves_padding():
    from bagi.agents.amago_episode_bridge import encoder_history

    first = amago_fields(episode(0))
    second = amago_fields(episode(1))
    masks = np.stack([first['obs']['action_mask'], second['obs']['action_mask']])
    history = np.stack([first['rl2s'], second['rl2s']])
    masks[1, 2] = 4
    history[1, 2] = 4
    before = history.copy()
    hidden = encoder_history(history, masks)
    np.testing.assert_array_equal(history, before)
    assert np.all(hidden[0] == 0) and np.all(hidden[1, :2] == 0)
    assert np.all(hidden[1, 2] == 4)
    # AMAGO InputNorm ignores rows whose concatenated inputs are all 4.
    obs = np.zeros((2, 3, WIDTH), dtype=np.float32)
    obs[1, 2] = 4
    pad = (np.concatenate((obs, hidden), -1) == 4).all(-1)
    np.testing.assert_array_equal(pad, [[False, False, False], [False, False, True]])


def test_encoder_information_match_rejects_padding_disagreement():
    from bagi.agents.amago_episode_bridge import encoder_history

    f = amago_fields(episode())
    history = f['rl2s'][None].copy()
    history[0, -1] = 4
    with pytest.raises(ValueError, match='padding mismatch'):
        encoder_history(history, f['obs']['action_mask'][None])
