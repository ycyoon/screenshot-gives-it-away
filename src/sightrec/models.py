"""Pinned revisions (commit hashes on the Hugging Face Hub) of every model checkpoint used in the paper.

Scripts that load a model look its revision up here, so a run always uses the same weights and processor files.
"""

REVISIONS = {
    "Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
    "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "Qwen/Qwen3-VL-32B-Instruct": "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "xlangai/OpenCUA-7B": "a2efb7d2b104d477a4a2666a357e79550a28aafc",
    "google/gemma-3-12b-it": "96b6f1eccf38110c56df3a15bffe176da04bfd80",
}


def revision(model_id, override=None):
    """Pinned revision of model_id; override (e.g. a --revision argument) takes precedence when given."""
    if override:
        return override
    if model_id not in REVISIONS:
        raise KeyError(f"no pinned revision for {model_id}; add it to sightrec.models.REVISIONS or pass --revision")
    return REVISIONS[model_id]
