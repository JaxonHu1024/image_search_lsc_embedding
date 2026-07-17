"""Local CSV parsing helpers shared by training datasets."""

import csv

from utils.local_paths import resolve_local_file


def read_csv_records(csv_path, required_columns):
    """Read an existing local CSV file and validate its header."""
    path = resolve_local_file(csv_path, "Training CSV")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        missing_columns = [column for column in required_columns if column not in fieldnames]
        if missing_columns:
            missing = ", ".join(missing_columns)
            raise ValueError(f"Training CSV is missing required columns: {missing}.")
        records = list(reader)

    if len(records) <= 1:
        raise ValueError("Training CSV must contain at least two samples.")
    for row_number, record in enumerate(records, start=2):
        for column in required_columns:
            value = record.get(column)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Training CSV row {row_number} has an empty required {column!r} value."
                )
    return records
