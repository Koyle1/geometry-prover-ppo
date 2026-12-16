import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPLITS = ("train", "validation", "test")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prepare(path, dest, verifier, workers):
    path, dest = Path(path), Path(dest)
    rows, seen, statements = [], set(), set()
    for item in read_rows(path):
        name, split = item["id"], item["split"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in seen or split not in SPLITS:
            raise ValueError(f"Invalid or duplicate ID or split: {name} / {split}")
        seen.add(name)
        statement = item["statement"].strip()
        key = " ".join(statement.split())
        if not key or key in statements:
            raise ValueError(f"Empty or repeated statement: {name}")
        statements.add(key)
        if "preamble" in item:
            context = item["preamble"]
        else:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", item["context"]):
                raise ValueError("Invalid context filename")
            context = (path.parent / "contexts" / (item["context"] + ".lean")).read_text()
        rows.append(dict(id=name, split=split, context=context.strip(),
                         statement=statement, proof=item["proof"]))
    counts = Counter(r["split"] for r in rows)
    if set(counts) != set(SPLITS):
        raise ValueError("Require nonempty train, validation and test splits")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(lambda row: verifier.check(row, row["proof"]), rows))
    failures = [(r["id"], v.status, v.detail) for r, v in zip(rows, checks) if not v.reward]
    if failures:
        raise ValueError(f"Reference proof check failed: {failures}")
    dest.mkdir(parents=True, exist_ok=True)
    metadata = dict(lean=verifier.version, counts=counts, sha256={},
                    source_sha256=digest(path.read_bytes()))
    for split in SPLITS:
        content = "".join(
            json.dumps({k: r[k] for k in ("id", "context", "statement")}, ensure_ascii=False) + "\n"
            for r in rows if r["split"] == split
        ).encode()
        (dest / f"{split}.jsonl").write_bytes(content)
        metadata["sha256"][split] = digest(content)
    (dest / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def load_split(dest, split, verifier):
    dest = Path(dest)
    metadata = json.loads((dest / "manifest.json").read_text())
    path = dest / f"{split}.jsonl"
    if metadata["lean"] != verifier.version or digest(path.read_bytes()) != metadata["sha256"][split]:
        raise ValueError("Lean version or dataset changed. Run prepare again.")
    return read_rows(path), metadata
