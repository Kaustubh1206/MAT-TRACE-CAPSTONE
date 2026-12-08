"""Read the versioned data artifacts used by the runtime and evaluators."""
import csv
import json
from io import StringIO
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATABASE_FILES = ("customers.json", "products.json", "orders.json", "payments.json", "policies.json", "transactions.json")


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc


def records_by_id(records, field):
    indexed = {}
    for record in records:
        key = record[field]
        if key in indexed:
            raise ValueError(f"Duplicate {field}: {key}")
        indexed[key] = record
    return indexed


def csv_text_lines(header, rows):
    """Encode CSV rows for the text artifact writer."""
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    for row in chain((header,), rows):
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(row)
        yield buffer.getvalue().removesuffix("\r\n")


def publish_artifacts(artifacts):
    """Write a set of text artifacts without overwriting an existing output."""
    written = []
    try:
        for path, lines in artifacts:
            temporary = None
            try:
                with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
                    temporary = Path(output.name)
                    for line in lines:
                        output.write(line + "\n")
                path.hardlink_to(temporary)
                written.append(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    except BaseException:
        for path in written:
            path.unlink()
        raise
