import numpy as np
import pytest

from bagi.agents.amago_episode_bridge import WIDTH, decode
from bagi.agents.amago_live_exchange import EpisodeExchange, ReceiptLedger


def obs(x=0):
    return np.full(WIDTH, x, dtype=np.float32)


def make_packet(episode_id=0, domain=1, learn=True):
    exchange = EpisodeExchange(episode_id, domain, learn, obs())
    exchange.propose(0, obs(), lambda history, legal: legal - 1)
    exchange.acknowledge(0, 1 if domain else 6, 0.5, False, True, obs(1))
    return exchange.packet()


def test_exact_retry_does_not_advance_policy():
    exchange = EpisodeExchange(0, 1, True, obs())
    calls = []

    def policy(history, legal):
        calls.append((len(history), legal))
        return 1

    assert exchange.propose(0, obs(), policy) == 1
    assert exchange.propose(0, obs(), policy) == 1
    assert calls == [(1, 2)]
    assert exchange.acknowledge(0, 1, 0.25, False, False, obs(1)) == 1
    assert exchange.acknowledge(0, 1, 0.25, False, False, obs(1)) == 1
    assert exchange.propose(1, obs(1), policy) == 1
    assert exchange.acknowledge(1, 1, 1, True, False, obs(2)) == 2
    ep = decode(exchange.packet())
    assert ep.actions.tolist() == [1, 1]
    assert calls == [(1, 2), (2, 2)]
    assert ep.terminated.tolist() == [False, True]


@pytest.mark.parametrize('fault', ['cursor', 'observation', 'illegal', 'ack', 'actual', 'retry'])
def test_fail_closed(fault):
    exchange = EpisodeExchange(0, 1, True, obs())
    if fault == 'cursor':
        with pytest.raises(ValueError):
            exchange.propose(1, obs(), lambda *args: 0)
    elif fault == 'observation':
        with pytest.raises(ValueError):
            exchange.propose(0, obs(1), lambda *args: 0)
    elif fault == 'illegal':
        with pytest.raises(ValueError):
            exchange.propose(0, obs(), lambda *args: 2)
    elif fault == 'ack':
        with pytest.raises(ValueError):
            exchange.acknowledge(0, 0, 1, False, True, obs(1))
    else:
        exchange.propose(0, obs(), lambda *args: 0)
        if fault == 'actual':
            with pytest.raises(ValueError):
                exchange.acknowledge(0, 1, 1, False, True, obs(1))
        else:
            exchange.acknowledge(0, 0, 1, False, False, obs(1))
            with pytest.raises(ValueError):
                exchange.acknowledge(0, 0, 2, False, False, obs(1))
    with pytest.raises(ValueError):
        exchange.packet()


def test_receipt_exactly_once_and_mode_isolation():
    ledger = ReceiptLedger(capacity=1)
    first = make_packet(domain=0)
    receipt = ledger.commit(0, True, first)
    assert ledger.commit(0, True, first) == receipt
    assert ledger.train_actions == [1, 0]
    assert len(ledger.replay[0]) == 1
    eval_packet = make_packet(1, 1, False)
    ledger.commit(1, False, eval_packet)
    ledger.commit(1, False, eval_packet)
    assert ledger.eval_actions == [0, 1]
    assert not ledger.replay[1]
    ledger.commit(2, True, first)
    assert ledger.train_actions == [2, 0]
    assert len(ledger.replay[0]) == 1 and ledger.replay[0][0][0] == 2


def test_stale_conflicting_and_future_receipts_rejected():
    ledger = ReceiptLedger()
    packet = make_packet()
    with pytest.raises(ValueError):
        ledger.commit(1, True, packet)
    ledger.commit(0, True, packet)
    with pytest.raises(ValueError):
        ledger.commit(0, False, packet)
    with pytest.raises(ValueError):
        ledger.commit(0, True, make_packet(domain=0))
    ledger.commit(1, True, packet)
    with pytest.raises(ValueError):
        ledger.commit(0, True, packet)
    assert ledger.train_actions == [0, 2] and ledger.next_id == 2


def test_evaluation_receipt_never_enters_replay():
    ledger = ReceiptLedger()
    packet = make_packet(0, 0, False)
    ledger.commit(0, False, packet)
    assert ledger.train_actions == [0, 0] and ledger.eval_actions == [1, 0]
    assert not ledger.replay[0] and not ledger.replay[1]


def test_same_observation_does_not_make_distinct_episode_duplicate():
    ledger = ReceiptLedger()
    packet = make_packet()
    ledger.commit(0, True, packet)
    ledger.commit(1, True, packet)
    assert ledger.train_actions[1] == 2
    assert [i for i, _ in ledger.replay[1]] == [0, 1]


def test_boundary_restore_preserves_exact_replay_rng_and_counters():
    from bagi.agents.amago_live_exchange import BoundaryReplay

    ledger = BoundaryReplay(2, 157)
    for i, domain in enumerate([0, 1, 0, 1, 0, 1]):
        packet = make_packet(i, domain, i != 3)
        ledger.commit(i, i != 3, packet)
    state = ledger.snapshot()
    expected = ledger.sample((2, 4))
    restored = BoundaryReplay.restore(state)
    assert restored.sample((2, 4)) == expected
    assert restored.snapshot() == ledger.snapshot()
    assert restored.train_actions == [3, 2] and restored.eval_actions == [0, 1]
    assert [i for i, _ in restored.replay[0]] == [2, 4]
    assert [i for i, _ in restored.replay[1]] == [1, 5]
    assert restored.commit(5, True, make_packet(5, 1)) == restored.last
    assert restored.next_id == 6


@pytest.mark.parametrize('fault', ['cursor', 'count', 'domain', 'digest', 'order', 'receipt'])
def test_bad_boundary_snapshot_fails(fault):
    from bagi.agents.amago_live_exchange import BoundaryReplay

    ledger = BoundaryReplay(3)
    for i, domain in enumerate([0, 0, 1]):
        ledger.commit(i, True, make_packet(i, domain))
    state = ledger.snapshot()
    if fault == 'cursor':
        state['next_id'] += 1
    elif fault == 'count':
        state['train_actions'][0] += 1
    elif fault == 'domain':
        state['replay'][0][0] = (0, make_packet(domain=1))
    elif fault == 'digest':
        packet = state['replay'][0][0][1]
        state['replay'][0][0] = (0, packet[:-1] + bytes([packet[-1] ^ 1]))
    elif fault == 'order':
        state['replay'][0].reverse()
    else:
        state['last']['digest'] = 'wrong'
    with pytest.raises(ValueError):
        BoundaryReplay.restore(state)


def test_sample_failure_does_not_advance_rng():
    from bagi.agents.amago_live_exchange import BoundaryReplay

    ledger = BoundaryReplay()
    ledger.commit(0, True, make_packet(domain=0))
    before = ledger.rng.getstate()
    with pytest.raises(ValueError):
        ledger.sample((2, 4))
    assert ledger.rng.getstate() == before
