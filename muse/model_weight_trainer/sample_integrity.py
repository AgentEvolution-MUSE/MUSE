"""Training eligibility, independent of rewards and rollout outcomes."""
from __future__ import annotations


def invalidate_sample(sample, reason: str, **metadata) -> None:
    """Disable training, retaining attention, original messages and raw rewards."""
    sample.extras = dict(getattr(sample, 'extras', None) or {})
    sample.extras['training_valid'] = False
    reasons = list(sample.extras.get('training_invalid_reasons', []))
    if reason not in reasons:
        reasons.append(reason)
    sample.extras['training_invalid_reasons'] = reasons
    integrity = dict(sample.extras.get('training_integrity', {}))
    integrity.update(metadata)
    sample.extras['training_integrity'] = integrity
    sample.prompt_loss_mask = [0] * len(sample.prompt_ids or [])
    sample.response_loss_mask = [0] * len(sample.response_ids or [])
    sample.loss_mask = sample.prompt_loss_mask + sample.response_loss_mask


def is_training_sample_valid(sample) -> bool:
    extras = getattr(sample, 'extras', None) or {}
    if extras.get('training_valid') is False or extras.get('truncated', False):
        return False
    response = getattr(sample, 'response_ids', None)
    if response is not None:
        if len(response) > sample.max_response_len:
            return False
        if len(sample.prompt_ids) + len(response) > sample.max_model_len:
            return False
    mask = getattr(sample, 'response_loss_mask', None)
    return mask is None or any(mask)


def validate_result_samples(result) -> bool:
    """Validate real Sample objects before selection or replay admission."""
    from muse.model_weight_trainer.step_mapping import validate_sample_step_mapping

    samples = result.get('training_sample')
    if not samples:
        return False
    valid = True
    for sample in samples:
        if not hasattr(sample, "response_ids") or not validate_sample_step_mapping(sample):
            valid = False
    return valid
