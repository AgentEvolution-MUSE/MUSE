"""Exact action/feedback mapping from recorded message token spans.

No tokenizer is used here: spans are recorded while CMT concatenates the actual
message token arrays. Legacy samples without that provenance fail closed.
"""
from __future__ import annotations


def _get(message, key, default=None):
    return message.get(key, default) if isinstance(message, dict) else getattr(message, key, default)


def _content(message):
    return str(_get(message, 'content', '') or '')


def build_step_mapping(messages, response_spans, response_length):
    """Return step IDs/texts for complete, consecutive response message spans.

    Trailing feedback can be absent from response tokens, but remains available
    in messages and is paired with the final executed action.
    """
    if not response_spans or response_length <= 0:
        raise ValueError('missing_response_spans')
    spans = [dict(span) for span in response_spans]
    first_index = spans[0]['message_index']
    if type(first_index) is not int or not 0 <= first_index < len(messages):
        raise ValueError('invalid_message_index')
    if any(_get(message, 'author') == 'llm' for message in messages[:first_index]):
        raise ValueError('skipped_trainable_action')
    cursor = 0
    step_ids = [-1] * response_length
    steps = []
    for offset, span in enumerate(spans):
        index, start, end = (span[key] for key in ('message_index', 'start', 'end'))
        if any(type(value) is not int for value in (index, start, end)):
            raise ValueError('noninteger_span')
        if index != first_index + offset or index >= len(messages):
            raise ValueError('nonconsecutive_messages')
        if start != cursor or not start < end <= response_length:
            raise ValueError('invalid_response_span')
        message = messages[index]
        role, author = _get(message, 'role'), _get(message, 'author')
        if role == 'assistant' and author == 'llm':
            step_index = len(steps)
            steps.append({'action': _content(message), 'observation': ''})
            step_ids[start:end] = [step_index] * (end - start)
        elif role in ('user', 'tool') and author in ('env', 'user') and steps:
            pass
        else:
            raise ValueError('unexpected_response_role_or_author')
        cursor = end
    if cursor != response_length or not steps:
        raise ValueError('incomplete_response_spans')

    # All actions from the first trainable message must be represented. Feedback
    # is paired from preserved messages, including the final stripped env turn.
    step_index = -1
    feedback = []
    for message in messages[first_index:]:
        role, author = _get(message, 'role'), _get(message, 'author')
        if role == 'assistant' and author == 'llm':
            if step_index >= 0:
                steps[step_index]['observation'] = '\n'.join(feedback)
            step_index += 1
            if step_index >= len(steps):
                raise ValueError('missing_action_span')
            feedback = []
        elif role in ('user', 'tool') and author in ('env', 'user') and step_index >= 0:
            feedback.append(_content(message))
        else:
            raise ValueError('unexpected_feedback_role_or_author')
    steps[step_index]['observation'] = '\n'.join(feedback)
    return {
        'step_ids': step_ids,
        'steps': steps,
        'metadata': {
            'version': 1,
            'response_spans': spans,
            'message_authors': [_get(message, 'author') for message in messages],
        },
    }


def validate_step_mapping(sample):
    """Return a diagnostic reason, or None for a verified explicit mapping."""
    try:
        metadata = (getattr(sample, 'extras', None) or {}).get('step_mapping')
        if not isinstance(metadata, dict) or metadata.get('version') != 1:
            return 'missing_exact_step_mapping'
        authors = metadata['message_authors']
        if len(authors) != len(sample.messages):
            return 'step_mapping_message_count_mismatch'
        messages = [
            {'role': _get(message, 'role'), 'content': _content(message), 'author': author}
            for message, author in zip(sample.messages, authors)
        ]
        expected = build_step_mapping(messages, metadata['response_spans'], len(sample.response_ids))
        ids = getattr(sample, 'step_ids', None)
        if ids is None or any(type(value) is not int for value in ids) or list(ids) != expected['step_ids']:
            return 'step_mapping_token_mismatch'
        if getattr(sample, 'steps', None) != expected['steps']:
            return 'step_mapping_text_mismatch'
        mask = sample.response_loss_mask
        if len(mask) != len(ids) or any(loss and step < 0 for loss, step in zip(mask, ids)):
            return 'step_mapping_loss_outside_action'
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return 'malformed_exact_step_mapping'
    return None


def validate_sample_step_mapping(sample):
    """Fail closed at collection/replay boundaries; return training eligibility."""
    from muse.model_weight_trainer.sample_integrity import invalidate_sample, is_training_sample_valid

    response = getattr(sample, "response_ids", None)
    if response is not None and (
        len(response) > sample.max_response_len
        or len(sample.prompt_ids) + len(response) > sample.max_model_len
    ):
        # Direct legacy collection can bypass CMT's ordinary truncation boundary.
        # The Sample method bounds storage and invalidates the trajectory.
        sample.truncate_output_ids()
    if not is_training_sample_valid(sample):
        if any(getattr(sample, "loss_mask", None) or []) or any(getattr(sample, "response_loss_mask", None) or []):
            invalidate_sample(sample, "ineligible_training_sample")
        return False
    reason = validate_step_mapping(sample)
    if reason is not None:
        invalidate_sample(sample, reason)
        return False
    return True
