"""Restore the experiment trees from the Git checkout and downloaded release assets."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def inside(base, name):
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ValueError(name)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Directory of downloaded experiment ZIP files")
    parser.add_argument("out", type=Path, help="New directory to create")
    parser.add_argument("--stage", choices=["preliminary", "semifinal", "both"], default="both")
    args = parser.parse_args()
    index = json.loads((ROOT / "docs/archive.json").read_text(encoding="utf8"))
    groups = {}
    for name, (digest, source, item) in index.items():
        stage = "semifinal" if name.startswith("semifinal/") else "preliminary"
        if args.stage in ("both", stage):
            groups.setdefault(source, []).append((name, digest, item))
    missing = [key for key in groups if key != "git" and not inside(args.assets.resolve(), key).is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    count = 0
    for key, rows in groups.items():
        archive = None if key == "git" else zipfile.ZipFile(inside(args.assets.resolve(), key))
        try:
            for name, digest, item in rows:
                data = archive.read(item) if archive else inside(ROOT, item).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"SHA-256 mismatch: {name}")
                target = inside(out, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
                count += 1
        finally:
            if archive:
                archive.close()
    print(f"Verified and restored {count} files to {out}")


if __name__ == "__main__":
    main()
