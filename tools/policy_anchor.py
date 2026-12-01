"""A single masked policy-preservation penalty; no optimizer operations."""
import torch


def masked_kl(reference, student, mask):
    if reference.shape != student.shape or student.ndim != 4:
        raise ValueError('policy shape mismatch')
    if mask.dtype != torch.bool or mask.shape != student.shape[:2] or not mask.any():
        raise ValueError('transition mask mismatch')
    p, q = reference.detach()[mask], student[mask]
    if not torch.isfinite(p).all() or not torch.isfinite(q).all():
        raise ValueError('nonfinite probabilities')
    # Illegal actions have exactly zero mass in both distributions.
    if (p < 0).any() or (q < 0).any() or ((p == 0) != (q == 0)).any():
        raise ValueError('legal support mismatch')
    return (p * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum(-1).mean()


def anchored_forward(agent, teacher, original, batch, log_step, record):
    captured = []
    handle = agent.actor.register_forward_hook(lambda _m, _i, out: captured.append(out.probs))
    try:
        base = original(batch, log_step)
    finally:
        handle.remove()
    if len(captured) != 1 or any(m.training for m in teacher.modules()):
        raise ValueError('unexpected actor forward or teacher mode')
    with torch.no_grad():
        emb = teacher.tstep_encoder(batch.obs, batch.rl2s)
        state, _ = teacher.traj_encoder(emb, time_idxs=batch.time_idxs)
        ref = teacher.actor(state, straight_from_obs={'action_mask': batch.obs['action_mask']}).probs
    mask = ~((batch.rl2s == 4).all(-1))[:, 1:]
    kl = masked_kl(ref[:, :-1], captured[0][:, :-1], mask)
    record(float(kl.detach()), int(mask.sum()), int(mask.shape[0]), float(base.detach()))
    return base + kl
