from typing import Dict, Any, Optional

class BaseTracker:
    """
    Base tracker. Fall back to this no-op BaseTracker when no tracker is enabled or loading fails.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def init(self, project: str, experiment_name: str, config: Dict[str, Any], workspace: Optional[str] = None, **kwargs):
        pass

    def log(self, data: Dict[str, Any], step: Optional[int] = None, **kwargs):
        pass

    def log_with_text(self, data: Dict[str, Any], texts: Dict[str, str], step: Optional[int] = None):
        """Track numeric data even when the backend has no text support."""
        self.log(data, step=step)

    def finish(self):
        pass
