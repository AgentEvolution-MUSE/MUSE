from typing import Dict, Any
from muse.tracker.base_tracker import BaseTracker
from muse.tracker.swanlab_tracker import SwanLabTracker
from muse.tracker.wandb_tracker import WandbTracker

def load_tracker(config: Dict[str, Any]) -> BaseTracker:
    """
    Dynamically load the experiment tracker according to config.
    Add the following to the YAML configuration:
    logging:
      tracker: "wandb"  # Options: "swanlab", "wandb", "none"
    """
    tracker_type = config.get("tracker", {}).get("type", "none").lower()

    if tracker_type == "swanlab":
        return SwanLabTracker(config)
    elif tracker_type == "wandb":
        return WandbTracker(config)
    else:
        return BaseTracker(config)
