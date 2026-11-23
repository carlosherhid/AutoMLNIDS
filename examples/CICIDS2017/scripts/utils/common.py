"""
Utility module containing common functions used by other scripts.
"""
import logging
import os
import random
import shutil
from datetime import datetime

import numpy as np
import torch
from autogluon.tabular.models.tabular_nn.torch.tabular_nn_torch import \
    TabularNeuralNetTorchModel
from autogluon.tabular.predictor import TabularPredictor
from utils.cpu_loading import allow_cpu_loading

SAFE_CPU_PERCENTAGE = 0.7


def get_default_cpu_number():
    return round(SAFE_CPU_PERCENTAGE * os.cpu_count())


def load_predictor(directory: str):
    allow_cpu_loading()
    # require_version_match=False / require_py_version_match=False: a predictor
    # saved by an older AutoGluon or Python (e.g. 1.1.x on Python 3.10) is loaded
    # by the cluster's AutoGluon (1.6.x on Python 3.11), which refuses to load
    # across either gap by default. Same-major-line upgrades (1.x -> 1.6.x) have
    # been fine in practice here; a 0.8.x predictor would be a different, riskier case.
    predictor = TabularPredictor.load(
        directory, verbosity=0, require_version_match=False, require_py_version_match=False)
    assert isinstance(predictor, TabularPredictor)
    predictor.evaluate_predictions
    patch_stale_predictor(predictor)
    return predictor


def patch_stale_predictor(predictor):
    """Predictors pickled under an older AutoGluon (e.g. 1.1.1) can be missing attributes that later AutoGluon
    versions' code unconditionally reads on the (feature generator / model)
    objects restored from that pickle - unpickling restores __dict__
    directly without re-running __init__, so the restored instance simply
    lacks whatever attribute was added after the predictor was originally
    saved, even though the currently-installed class expects it.
    require_version_match=False only silences AutoGluon's own compatibility
    *warning*, it doesn't backfill missing attributes. Each sub-patch below
    was added reactively as a specific AttributeError surfaced when calling
    predict_proba()/evaluate() on a predictor saved by AutoGluon 1.1.1
    under the cluster's AutoGluon 1.6.2 - there may be more; add them here
    as they turn up rather than patching individual call sites. Call this
    right after TabularPredictor.load() and before any predict_proba()/
    evaluate() call.
    """
    _patch_stale_feature_generators(predictor)
    _patch_stale_trainer_models(predictor)


def _patch_stale_feature_generators(predictor):
    """`passthrough`, read by AbstractFeatureGenerator.transform() since
    AutoGluon added optional passthrough-feature support: default to
    disabled, matching the original predictor's actual behavior since it
    predates the attribute entirely."""
    def patch_one(generator):
        if not hasattr(generator, 'passthrough'):
            generator.passthrough = False
        nested = getattr(generator, 'generators', None)
        if not nested:
            return
        for stage in nested:
            for sub_generator in (stage if isinstance(stage, (list, tuple)) else [stage]):
                patch_one(sub_generator)

    patch_one(predictor._learner.feature_generator)


def _patch_stale_trainer_models(predictor):
    """AutoGluon model objects (TabularNeuralNetTorchModel is the only model
    type this project ever loads out of a predictor) gained several new
    instance attributes over time that AbstractModel's methods/properties
    read unconditionally - same story as _patch_stale_feature_generators():
    a predictor pickled before an attribute existed simply lacks it.
    Patched at the class level rather than by walking
    predictor._trainer.get_model_names() and load_model()-ing each one,
    which would force-load every model in the ensemble from disk just to
    patch it; a class-level default only takes effect for instances that
    don't already have their own instance attribute (old pickles), so it
    can't shadow a correctly-set value on a freshly-trained model. Known
    attributes (add more here as they surface - this has been a recurring
    one-at-a-time discovery):
      - _model_specific_feature_generators: read by
        AbstractModel._preprocess_model_specific() as `== "NOTSET"` - that
        string is the class's own sentinel default (resolved lazily on
        first real use), not a guessed value.
      - _temperature_scalar: read by the AbstractModel.temperature_scalar
        property as `is not None` - None means "no temperature scaling",
        the correct default for a predictor trained before temperature
        scaling existed.
    """
    class_level_defaults = {
        '_model_specific_feature_generators': 'NOTSET',
        '_temperature_scalar': None,
    }
    for attr, default in class_level_defaults.items():
        if not hasattr(TabularNeuralNetTorchModel, attr):
            setattr(TabularNeuralNetTorchModel, attr, default)


def set_seed(default=0):
    """Function for setting the seed"""
    seed = int(os.environ.get('PYTHONHASHSEED', default))

    np.random.seed(seed)
    random.seed(seed)

    try:
        torch.manual_seed(seed)
    except ModuleNotFoundError:
        pass
    return seed


def create_dir(name: str, overwrite=False):
    """Function to create a directory and, in case, overwrite or
    backup the old one if already present. If already exists,
    the old one is backed up.

    Args:
        name (str): name of the directory to be created
    """
    try:
        os.makedirs(name)
    except FileExistsError:
        if overwrite is None:
            pass
        elif overwrite is False:
            os.rename(name, name + '_backup_' + datetime.now().strftime('%m-%d-%Y_%H-%M-%S'))
            os.makedirs(name)
        elif overwrite is True:
            shutil.rmtree(name)
            os.makedirs(name)


def get_logger(name: str, filepath: str = None, log_level: int = logging.INFO) -> logging.Logger:
    """Function to create a logger, or return the existing one"""
    if name not in logging.Logger.manager.loggerDict:
        logger = logging.getLogger(name)
        handlers = [logging.StreamHandler()]
    else:
        logger = logging.getLogger(name)
        handlers = logger.handlers
    logger.setLevel(log_level)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    if filepath and not any(isinstance(x, logging.FileHandler) for x in logger.handlers):
        handlers.append(logging.FileHandler(filepath, mode='w'))
    for handle in handlers:
        handle.setLevel(log_level)
        handle.setFormatter(formatter)
        logger.addHandler(handle)
    return logger
