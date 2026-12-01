"""Optional symbolic stores and their lazy, independently owned embedding service.

Disabled stores expose only empty read/lifecycle operations. They deliberately do
not implement mutation methods: routing an evolver into a disabled store fails.
"""
from collections import defaultdict
from threading import Lock


SYMBOLIC_SECTIONS = ("experience", "general_principles", "functional_toolset")


def component_enabled(config, section):
    value = config.get(section)
    if value is None:
        return False
    if not isinstance(value, dict):
        raise ValueError(f"{section} must be a mapping or null")
    return value.get("enabled", True) is not False


class SymbolicEmbedding:
    """Load the paper embedding model only on first symbolic retrieval."""
    def __init__(self, config):
        self.config = config.get("symbolic_embedding", {})
        self.model = None
        self.lock = Lock()

    def get_model(self):
        if self.model is None:
            with self.lock:
                if self.model is None:
                    import torch
                    from sentence_transformers import SentenceTransformer
                    self.model = SentenceTransformer(
                        self.config.get("model", "Alibaba-NLP/gte-Qwen2-1.5B-instruct"),
                        device=self.config.get("device", "cuda:0"),
                        model_kwargs={"torch_dtype": torch.bfloat16},
                    )
        return self.model

    def offload_to_cpu(self):
        if self.model is not None:
            self.model = self.model.to("cpu")

    def reload_to_gpu(self):
        if self.model is not None:
            self.model = self.model.to(self.config.get("device", "cuda:0"))


class DisabledStore:
    """Empty lifecycle adapter; no manager, generator or model is constructed."""
    enabled = False
    selection_revision = 0

    def __bool__(self):
        return False

    def offload_to_cpu(self):
        pass

    def reload_to_gpu(self):
        pass

    def _mark_selection_dirty(self):
        self.selection_revision += 1


class DisabledExperience(DisabledStore):
    def __init__(self, embedding=None):
        self.embedding = embedding
        self.experiences = []
        self.task_experience_index = defaultdict(set)
        self.total_retrieval_calls = 0
        self.previous_task_scores = {}
        self.embeddings_tensor = None
        self.document_embeddings_tensor = None

    @property
    def embed_model(self):
        return self.embedding.get_model() if self.embedding else None

    def get_embed_model(self):
        return self.embed_model

    def encode_query(self, query):
        # Tool-only retrieval retains the original shared query encoding.
        if self.embedding is None:
            return None
        import torch
        with torch.no_grad():
            return self.embed_model.encode(query, convert_to_tensor=True, show_progress_bar=False, normalize_embeddings=True)

    def retrieve(self, *args, **kwargs):
        return []

    def record_dynamic_retrievals(self, *args, **kwargs):
        pass

    def _rebuild_index(self):
        self.task_experience_index = defaultdict(set)

    def offload_to_cpu(self):
        if self.embedding:
            self.embedding.offload_to_cpu()

    def reload_to_gpu(self):
        if self.embedding:
            self.embedding.reload_to_gpu()


class DisabledPrinciple(DisabledStore):
    def __init__(self):
        self.principles = []
        self.principle_embeddings = None
        self.runtime_applicability_enabled = False

    def get_principles(self):
        return []

    get_active_principles = get_principles


class DisabledToolset(DisabledStore):
    def __init__(self):
        self.tools = {}
        self.code_snippets = {}
        self.previous_test_task_scores = {}
        self._tool_order = []
        self.tool_embeddings = None
        self.expand_on_call = False

    def retrieve_relevant_tools(self, *args, **kwargs):
        return []

    def filter_by_score(self, tools):
        return []

    def get_used_tool_names_from_trajectory(self, *args, **kwargs):
        return []

    get_defined_tool_names_from_trajectory = get_used_tool_names_from_trajectory

    def get_toolset_code(self, *args, **kwargs):
        return ""


def load_symbolic_stores(config, *, inference_fn, batch_inference_fn):
    """Resolve explicit store selections; omitted sections never import factories."""
    from muse.plugins import load_plugins, registry
    load_plugins(config)
    config = {key: value for key, value in config.items() if key not in SYMBOLIC_SECTIONS or value is not None}
    enabled = {name: component_enabled(config, name) for name in SYMBOLIC_SECTIONS}
    embedding = SymbolicEmbedding(config) if any(enabled.values()) and not enabled["experience"] else None
    experience = (
        registry.resolve("experience", config["experience"].get("type", "base"))(config)
        if enabled["experience"] else DisabledExperience(embedding)
    )
    principle = (
        registry.resolve("principle", config["general_principles"].get("type", "base"))(
            config, agent_async_inference_fn=inference_fn,
            agent_async_batch_inference_fn=batch_inference_fn)
        if enabled["general_principles"] else DisabledPrinciple()
    )
    toolset = (
        registry.resolve("toolset", config["functional_toolset"].get("type", "base"))(
            config, embed_model_provider=experience.get_embed_model,
            agent_async_inference_fn=inference_fn)
        if enabled["functional_toolset"] else DisabledToolset()
    )
    return experience, principle, toolset
