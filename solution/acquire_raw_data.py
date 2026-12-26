# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Download the author's public raw sensory v4 data, with immutable checksums.

AI-assisted acquisition utility. It downloads data only; it never executes remote code.
Official contest attachments remain separate user-provided inputs.
"""

from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

MANIFEST = {
    "record": "https://zenodo.org/records/23624915",
    "version": "v4",
    "published": "2026-10-24",
    "source_url": "https://zenodo.org/records/23624915/files/Raw%20sensory%20data%20anonymized.csv",
    "bytes": 321065,
    "md5": "a8f911d8c0061e096abf3b087678e164",
    "sha256": "78525c8cbbbd498578c451b06641969a20ada87d0fe4c67fe1e634ad34569628",
}


def verify(path):
    data = Path(path).read_bytes()
    actual = {
        "bytes": len(data),
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    for key, value in actual.items():
        if value != MANIFEST[key]:
            raise ValueError(f"Author raw v4 checksum mismatch: {key}")
    return actual


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", type=Path)
    p.add_argument(
        "--destination",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "references/zenodo_v4_2026-10-24/Raw sensory data anonymized.csv",
    )
    args = p.parse_args()
    if args.check:
        print(
            json.dumps(
                {"status": "verified", "file": args.check.name, **verify(args.check)}, indent=2
            )
        )
        return
    target = args.destination.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(
            json.dumps(
                {"status": "already_verified", "file": target.name, **verify(target)}, indent=2
            )
        )
        return
    req = urllib.request.Request(
        MANIFEST["source_url"],
        headers={"User-Agent": "MathorCup academic reproducibility data acquisition"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read(2_000_000)
    actual = {
        "bytes": len(data),
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    if any(actual[k] != MANIFEST[k] for k in actual):
        raise ValueError("Downloaded data differ from the verified v4 file; nothing written")
    target.write_bytes(data)
    (target.parent / "source_manifest.json").write_text(
        json.dumps(MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "downloaded_verified", "file": target.name, **actual}, indent=2))


if __name__ == "__main__":
    main()
