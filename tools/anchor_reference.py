"""Competence-qualified reference selection, independent of anchor activation."""
import hashlib
import json


def capture_early(point, success, interval, budget, *, smoke=False):
    """Only first positive monitor before midpoint; smoke exercises save path."""
    if not 0 <= success <= 1 or interval <= 0 or budget < 4 * interval:
        raise ValueError('invalid reference selection input')
    return point == interval and point < budget // 2 and (smoke or success >= 0.9)


def reference_choice(path, *, qualified):
    """Read-only selection; missing metadata or bytes must not silently fallback."""
    early = path.with_name('early.pt')
    metadata = path.with_name('early-reference.json')
    if early.exists() != metadata.exists():
        raise ValueError('incomplete early reference')
    if qualified and early.exists():
        record = json.loads(metadata.read_text())
        if hashlib.sha256(early.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('early reference digest mismatch')
        return early, record
    if early.exists():
        raise ValueError('unexpected early reference in fixed arm')
    return path, None


def validate_reference(state, learner, record):
    """Verify source, learner compatibility and exact earlier saved boundary."""
    import os

    if (state['format'] != 'amago-live-rehearsal-v1'
            or state['source'] != os.environ['GITHUB_SHA']
            or state['seed'] != learner.seed or state['profile'] != learner.profile
            or state['versions'] != learner.versions
            or state['updates'] != state['target_updates']
            or not 0 < state['updates'] < learner.updates
            or state['updates'] != record['status']['updates']
            or state['training_digest'] != record['status']['training_digest']):
        raise ValueError('incompatible early reference')
