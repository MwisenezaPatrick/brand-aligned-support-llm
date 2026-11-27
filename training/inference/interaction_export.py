"""Export privacy-conscious support interaction records as JSONL."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from training.inference.interaction_record import InteractionRecord


def export_interaction_records(
    records: Iterable[InteractionRecord],
    path: str | Path,
    *,
    append: bool = False,
    overwrite: bool = False,
) -> int:
    """Export validated interaction records as one JSON object per line.

    Existing files are protected by default. Set append=True to append
    records, or overwrite=True to replace the destination.

    Returns the number of records written.
    """
    if not isinstance(append, bool) or not isinstance(overwrite, bool):
        raise TypeError("append and overwrite must be booleans")

    if append and overwrite:
        raise ValueError("append and overwrite cannot both be true")

    if isinstance(records, (str, bytes, dict)):
        raise TypeError("records must be an iterable of InteractionRecord objects")

    if not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of InteractionRecord objects")

    validated: list[InteractionRecord] = []

    for record in records:
        if not isinstance(record, InteractionRecord):
            raise TypeError("every item must be an InteractionRecord")
        validated.append(record)

    destination = Path(path)

    if not destination.parent.exists():
        raise FileNotFoundError(
            f"parent directory does not exist: {destination.parent}"
        )

    if destination.exists() and not (append or overwrite):
        raise FileExistsError(f"destination already exists: {destination}")

    lines = "".join(record.to_json() + "\n" for record in validated)

    if append:
        needs_separator = False
        if destination.exists() and destination.stat().st_size > 0 and lines:
            with destination.open("rb") as existing:
                existing.seek(-1, 2)
                needs_separator = existing.read(1) not in (b"\n", b"\r")

        with destination.open("a", encoding="utf-8", newline="\n") as handle:
            if needs_separator:
                handle.write("\n")
            handle.write(lines)
    else:
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(lines)

    return len(validated)
