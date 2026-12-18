"""Verify the eight BeltCrack14ks V1 volumes against the ScienceDB catalogue."""

import argparse
import hashlib
import json
from pathlib import Path

# Dataset 10.57760/sciencedb.31181, V1/BeltCrack14ks(all).
# MD5 is the publisher's transfer checksum. Also report local SHA-256.
VOLUMES = (
    (2147483648, "20ad695de75019c98b1d57c7a7cabed8"),
    (2147483648, "9cd85ca2903fa54375c6ed6f8feea65d"),
    (2147483648, "b7d38984ebfcf5f4a7b5c22933e4ad22"),
    (2147483648, "f15858258f466e3a477cafc30c4d5260"),
    (2147483648, "f04295567c960d80f716f2191da94ccc"),
    (2147483648, "d9d8ec8755bd83907354ecba9a0a70aa"),
    (2147483648, "44a405bd78f5118176dd750647b4092c"),
    (1110730240, "5c78f928cdee10969e1beba84e082d99"),
)


def verify_volumes(directory):
    rows = []
    for number, (size, expected) in enumerate(VOLUMES, 1):
        name = f"BeltCrack14ks.part{number:02d}.rar"
        path = directory / name
        row = dict(name=name, expected_bytes=size, expected_md5=expected)
        rows.append(row)
        if not path.is_file():
            row["status"] = "missing"
            continue
        row["bytes"] = path.stat().st_size
        if row["bytes"] != size:
            row["status"] = "size_mismatch"
            continue
        md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                md5.update(block)
                sha.update(block)
        row.update(md5=md5.hexdigest(), sha256=sha.hexdigest())
        row["status"] = "verified" if row["md5"] == expected else "checksum_mismatch"
    return {"dataset": "BeltCrack14ks V1", "volumes": rows,
            "verified": all(r["status"] == "verified" for r in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        report = verify_volumes(args.directory)
    except OSError as exc:
        parser.exit(1, f"Archive verification failed: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
