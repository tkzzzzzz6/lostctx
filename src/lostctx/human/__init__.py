"""S6 human annotation and conditional human baseline helpers (Latin square + Prolific I/O)."""

from .latin_square import (
    build_latin_square,
    flatten_assignments,
    verify_latin_square,
)
from .prolific import (
    export_prolific_tasks,
    filter_attention_checks,
    import_prolific_responses,
    summarize_human_baseline,
)

__all__ = [
    "build_latin_square",
    "export_prolific_tasks",
    "filter_attention_checks",
    "flatten_assignments",
    "import_prolific_responses",
    "summarize_human_baseline",
    "verify_latin_square",
]
