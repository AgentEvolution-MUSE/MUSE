"""Compatibility namespace; new extensions use muse.model_weight_trainer."""
from pathlib import Path
from muse import model_weight_trainer as _canonical
__path__ = [str(Path(__file__).parent), *_canonical.__path__]
load_trainer = _canonical.load_model_weight_trainer

def __getattr__(name):
    return getattr(_canonical, name)
