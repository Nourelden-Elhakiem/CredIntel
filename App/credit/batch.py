"""Bounded CSV parsing. Export only validated fields and generated results."""

import csv
from io import StringIO

import pandas as pd

from .schema import validate

LIMIT = 10_000


def parse_csv(payload, *, drop_extra=True):
    if len(payload) > 2 * 1024 * 1024:
        raise ValueError("Choose a file up to 2 MiB.")
    try:
        text = payload.decode("utf-8-sig")
        if "\x00" in text:
            raise ValueError("Binary content found. Choose a UTF-8 CSV file.")
        reader = csv.reader(StringIO(text, newline=""), strict=True)
        header = next(reader, [])
        if not header or len(header) > 64:
            raise ValueError("Provide a header with up to 64 columns.")
        rows = []
        for line, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Unexpected column count at CSV record {line}.")
            if len(rows) >= LIMIT:
                raise ValueError(f"Choose up to {LIMIT:,} rows.")
            rows.append(row)
    except (UnicodeError, csv.Error) as error:
        raise ValueError(
            "Use a valid comma-separated UTF-8 CSV with balanced quotes."
        ) from error
    return validate(pd.DataFrame(rows, columns=header), drop_extra=drop_extra)


def export_csv(results, name, threshold):
    frame = results.assign(model=name, threshold=threshold)
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
