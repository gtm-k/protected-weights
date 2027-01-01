"""Scoring input helpers that load without ``quantlab.run``.

Moved unchanged from ``quantlab.run`` (cloud32-v2 P1b); ``quantlab.run`` re-imports every name.
"""

from pathlib import Path
from typing import NoReturn, cast

from quantlab import ErrorCode, ErrorSection, PilotError
from quantlab.evaluate import Tokenizer

Record = dict[str, object]
_WIKI_MATCH = (
    "row_count",
    "row_order_sha256",
    "joined_text_sha256",
    "token_count",
    "target_count",
    "token_sha256",
    "max_targets",
)
_ARC_MATCH = (
    "n",
    "item_order_sha256",
    "choices_total",
    "choice_counts",
    "tokenization_sha256",
    "merge_events",
)


def _fail(
    code: ErrorCode = ErrorCode.INTEGRITY, section: ErrorSection = ErrorSection.EXPOSURE
) -> NoReturn:
    raise PilotError(code, section)


def _record(value: object) -> Record:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        _fail()
    return cast(Record, value)


def match_scored_inputs(
    wikitext_score: Record | None,
    arc_score: Record | None,
    confirmation_inputs: Record,
) -> None:
    for section, score, fields in [
        ("wikitext", wikitext_score, _WIKI_MATCH),
        ("arc", arc_score, _ARC_MATCH),
    ]:
        if score is None:
            continue
        audit = _record(confirmation_inputs.get(section))
        if any(
            field not in score or field not in audit or score[field] != audit[field]
            for field in fields
        ):
            _fail(ErrorCode.FREEZE_MISMATCH, ErrorSection.AUDIT)


def _dataset_rows(wiki_path: Path, arc_path: Path) -> tuple[list[str], list[Record]]:
    import pyarrow.parquet as parquet  # type: ignore[import-untyped]
    wiki = parquet.read_table(wiki_path).to_pylist()
    arc = parquet.read_table(arc_path).to_pylist()
    if not wiki or not arc or any(not isinstance(row.get("text"), str) for row in wiki):
        _fail(ErrorCode.PROTOCOL_INVALID, ErrorSection.WIKITEXT)
    return [row["text"] for row in wiki], cast(list[Record], arc)


def _local_tokenizer(config_dir: Path) -> Tokenizer:
    from transformers import AutoTokenizer
    return cast(Tokenizer, AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]  # Pinned tokenizer factory is untyped.
        str(config_dir), local_files_only=True, trust_remote_code=False, token=False,
    ))
