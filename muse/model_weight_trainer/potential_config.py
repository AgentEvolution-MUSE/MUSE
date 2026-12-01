"""Validate the prefix-expectation scoring protocol used by MUSE."""


def validate_potential_signal_options(config):
    from muse.model_weight_trainer.potential_scoring_recovery import recovery_options
    recovery_options(config)
    expected = {'potential_method': 'choice_logits',
                'potential_choice_aggregation': 'expectation',
                'potential_scoring_scope': 'prefix'}
    for name, value in expected.items():
        if str(config.get(name, value)).lower() != value:
            raise ValueError(f'MUSE requires {name}={value!r}')
    if not isinstance(config.get('potential_strict_scoring', False), bool):
        raise ValueError('potential_strict_scoring must be a boolean')
    return 'expectation', 'prefix'
