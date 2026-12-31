"""Counterfactual configuration and objective, independent of the main CLI.

The simple path has three scientific hyperparameters. Historical modes retain
their original defaults and checkpoint architecture.
"""
import math

from warm_up import counterfactual_delta

SIMPLE_FIXED = {
    'cf_start_epoch': 10,
    'cf_ramp_epochs': 0,
    'cf_margin': 0.0,
    'cf_l1': 0.0,
    'cf_eval_lamb': 0.0,
    'cf_refine_lamb': 1.0,
    'cf_param_lamb': 1.0,
}
LEGACY_DEFAULTS = {
    **SIMPLE_FIXED,
    'cf_ramp_epochs': 20,
    'cf_eval_lamb': 1.0,
}


def configure_counterfactual(config):
    """Resolve mode-specific defaults; reject irrelevant tuning in simple mode."""
    if not config.enable_cf:
        return
    simple = config.cf_mode == 'simple'
    if config.cf_mode not in ('simple', 'learned', 'search'):
        raise ValueError('unknown cf_mode: ' + str(config.cf_mode))
    if simple and config.cf_inference == 'search':
        raise ValueError('simple mode has no evaluator; use a legacy learned/search checkpoint for search inference')
    if config.cf_mode == 'search' and config.cf_inference == 'learned':
        raise ValueError('search mode has no correction heads')
    defaults = SIMPLE_FIXED if simple else LEGACY_DEFAULTS
    for name, default in defaults.items():
        value = getattr(config, name, None)
        if simple and value is not None and value != default:
            raise ValueError('--' + name + ' is fixed in simple mode; use --cf_mode learned or search for legacy options')
        setattr(config, name, default if value is None else value)
    if config.cf_delta_max is None:
        config.cf_delta_max = 0.3 if simple else 0.5
    if simple:
        if config.cf_lamb is None:
            config.cf_lamb = 1.0
        if not math.isfinite(config.cf_lamb) or config.cf_lamb <= 0:
            raise ValueError('--cf_lamb must be finite and positive')
    elif config.cf_lamb is not None:
        raise ValueError('--cf_lamb is only used in simple mode')
    counterfactual_delta(0, config.cf_start_epoch, config.cf_beta,
                         config.cf_delta_max, config.cf_ramp_epochs)
    if config.cf_chunk_size < 1:
        raise ValueError('--cf_chunk_size must be positive')
    for name in ('cf_margin', 'cf_l1', 'cf_eval_lamb', 'cf_refine_lamb', 'cf_param_lamb'):
        value = getattr(config, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError('--' + name + ' must be finite and non-negative')
    if config.mode.lower() == 'train':
        if not simple and config.cf_eval_lamb <= 0:
            raise ValueError('legacy modes require positive --cf_eval_lamb')
        if config.cf_mode == 'learned' and config.cf_param_lamb == 0 and config.cf_refine_lamb == 0:
            raise ValueError('learned correction heads require a positive parameter or refine weight')
        if config.epochs <= config.cf_start_epoch:
            raise ValueError('counterfactual training requires epochs > cf_start_epoch')


def counterfactual_objective(config, info):
    """The actual differentiable auxiliary loss. No evaluator in simple mode."""
    if config.cf_mode == 'simple':
        return config.cf_lamb * (info['parameter_loss'] + info['refine_loss'])
    return (config.cf_eval_lamb * info['evaluator_loss']
            + config.cf_refine_lamb * info['refine_loss']
            + config.cf_param_lamb * info['parameter_loss'])
