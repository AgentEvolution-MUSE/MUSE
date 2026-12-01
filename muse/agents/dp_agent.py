"""Compatibility name for the unified asynchronous MUSE Agent.

Data and tensor parallelism are owned by the shared vLLM/VERL runtimes.  The
old implementation spawned one Ray actor and one synchronous vLLM engine per
data-parallel shard, duplicating model ownership and defeating continuous
batching.  Existing ``agent_type: dp`` configurations may keep their name while
using the same async inference implementation as :class:`MUSEAgent`.
"""

from muse.agents.base_agent import MUSEAgent


class MUSEDPAgent(MUSEAgent):
    """Backward-compatible configuration alias for :class:`MUSEAgent`."""
