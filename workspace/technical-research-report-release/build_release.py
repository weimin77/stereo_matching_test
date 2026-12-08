#!/usr/bin/env python3
"""Build a reproducible ZIP and SHA-256 checksum for the personal skill."""

import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

NAME = "technical-research-report"
VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent
IGNORED = {"__pycache__", ".git", ".venv", ".pytest_cache"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-dir", type=Path, default=Path.home() / ".copilot" / "skills" / NAME)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    try:
        source = args.skill_dir.expanduser().resolve()
        if not (source / "SKILL.md").is_file():
            raise ValueError(f"Missing SKILL.md in {source}")
        files = {name: (ROOT / "package" / name).read_bytes() for name in ("INSTALL.md", "install.py")}
        for item in source.rglob("*"):
            relative = item.relative_to(source)
            if any(part in IGNORED for part in relative.parts) or item.suffix == ".pyc":
                continue
            if item.is_symlink():
                raise ValueError(f"Symbolic links are not allowed in the source skill: {item}")
            if item.is_file():
                files[f"{NAME}/{relative.as_posix()}"] = item.read_bytes()
        manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items()))
        files["SHA256SUMS"] = manifest.encode("utf-8")
        output = args.output_dir.expanduser()
        output.mkdir(parents=True, exist_ok=True)
        filename = f"{NAME}-{VERSION}.zip"
        archive = output / filename
        checksum = output / f"{filename}.sha256"
        if archive.exists() or checksum.exists():
            raise FileExistsError(f"Release output already exists in {output}; choose another output directory.")
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(f"{NAME}-{VERSION}/{name}", (2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        data = content.getvalue()
        with archive.open("xb") as stream:
            stream.write(data)
        with checksum.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{hashlib.sha256(data).hexdigest()}  {filename}\n")
        print(f"Created {archive}")
        print(f"Created {checksum}")
        print(f"Packaged {len(files) - 1} verified files; no dependencies are bundled.")
        return 0
    except (OSError, ValueError) as error:
        print(f"Release build failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())