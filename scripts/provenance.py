"""Check historical hashes against immutable source snapshots, not formatted code."""

from hashlib import sha256
from pathlib import Path


def verify_source(root, relative, expected):
    """Accept only an actual file whose bytes match the recorded SHA-256."""
    root = Path(root)
    candidates = [root / "provenance/original_sources" / relative, root / relative]
    candidates.extend((root / "results").glob("*/source/" + relative))
    for path in candidates:
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
            return path
    raise ValueError(f"No matching historical source: {relative} ({expected})")
