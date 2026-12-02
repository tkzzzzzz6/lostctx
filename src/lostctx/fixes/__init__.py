"""S5 fix variants (X1 instruction, X2 quote+gist, X3o/X3w schema fields, X4 server gate)."""

from .variants import (
    FIELDS,
    FILL_PROMPT,
    X1_EN,
    X1_ZH,
    QuoteGistWrapper,
    SchemaWrapper,
    SimpleSpanAligner,
    batch_field_accuracy,
    field_accuracy,
    kind_of,
    oracle_fields,
    window_text,
    x1_instruction,
    x4_tools,
)

__all__ = [
    "FIELDS",
    "FILL_PROMPT",
    "QuoteGistWrapper",
    "SchemaWrapper",
    "SimpleSpanAligner",
    "X1_EN",
    "X1_ZH",
    "batch_field_accuracy",
    "field_accuracy",
    "kind_of",
    "oracle_fields",
    "window_text",
    "x1_instruction",
    "x4_tools",
]
