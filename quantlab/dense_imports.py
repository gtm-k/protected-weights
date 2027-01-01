"""Dense Transformers import selection; imports only the standard library at module level.

``dense_transformers_imports`` moved unchanged from the retired ``quantlab/hf32_run.py``
(cloud32-v2 P1b). Call it before anything imports transformers: ``quantlab.load`` does so at
module load, and once ``transformers.cache_utils`` is loaded an importable hqq is loaded too.
"""


def dense_transformers_imports() -> None:
    """Select dense Transformers imports without its optional HQQ cache backend."""
    # Pinned Transformers 4.55.2 cache_utils eagerly imports installed HQQ when
    # this integration is enabled. Dense BF16 scoring needs no quantized cache.
    # This changes only the process's backend selection, never package metadata.
    from transformers.utils import import_utils
    import_utils._hqq_available = False
