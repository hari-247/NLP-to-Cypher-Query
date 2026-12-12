"""Fetch known deps.dev dependency graph snapshots and verify canonical digests."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

API = "https://api.deps.dev/v3/systems/npm/packages"
MAX_BYTES = 1_000_000
DATA = Path(__file__).resolve().parents[1] / "data"
FIXTURES = {
    ("axios", "1.7.9"): "30d059ed3cd7205ea6792835d7e2e02d7abe53deff82ba1ff9207cfdcfc09128",
    ("chalk", "4.1.2"): "bdecf8e263629ddb1316abf31dc4eda48e8a4b5c427294e19011d0af034a8875",
    ("debug", "4.3.7"): "65accd3307f6f1b8a88f00d0b9a4892ab377cfac94a775c52492e8aca9a58aaa",
}


def canonical_bytes(data: bytes) -> bytes:
    return json.dumps(json.loads(data), sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify(data: bytes, expected: str) -> bytes:
    canonical = canonical_bytes(data)
    if hashlib.sha256(canonical).hexdigest() != expected:
        raise ValueError("dependency snapshot differs from the verified version")
    return canonical


def validated_fixtures(data_dir: Path = DATA) -> dict[Path, bytes]:
    resolved = {}
    for (package, version), digest in FIXTURES.items():
        path = data_dir / f"{package}@{version}.json"
        try:
            if path.is_file():
                verified = verify(path.read_bytes(), digest)
            else:
                with urlopen(f"{API}/{package}/versions/{version}:dependencies", timeout=15) as response:
                    raw = response.read(MAX_BYTES + 1)
                if len(raw) > MAX_BYTES:
                    raise ValueError("dependency graph exceeds size limit")
                verified = verify(raw, digest)
        except (ValueError, OSError) as error:
            raise ValueError(f"{path.name}: {error}") from error
        resolved[path] = verified
    return resolved


def main():
    try:
        fixtures = validated_fixtures()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    DATA.mkdir(exist_ok=True)
    for path, content in fixtures.items():
        if not path.exists():
            temporary = path.with_suffix(".download")
            temporary.write_bytes(content + b"\n")
            temporary.replace(path)
        print(f"Verified {path.name}")


if __name__ == "__main__":
    main()
