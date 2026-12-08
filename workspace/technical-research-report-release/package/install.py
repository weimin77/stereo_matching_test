#!/usr/bin/env python3
"""Install the verified technical-research-report skill without overwriting an existing copy."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path, PurePosixPath

SKILL_NAME = "technical-research-report"
PACKAGE = Path(__file__).resolve().parent


def verify_package(package):
    manifest = package / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError("Missing SHA256SUMS; extract the complete release archive first.")
    recorded = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        path = PurePosixPath(name)
        if not separator or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("Invalid SHA256SUMS entry.")
        if path.is_absolute() or not path.parts or ".." in path.parts or "\\" in name or name in recorded:
            raise ValueError(f"Invalid or duplicate manifest path: {name}")
        if path.parts[0] != SKILL_NAME and name not in ("INSTALL.md", "install.py"):
            raise ValueError(f"Unexpected manifest path: {name}")
        target = package.joinpath(*path.parts)
        if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(package.resolve()):
            raise ValueError(f"Missing or unsafe package file: {name}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        recorded.add(name)
    required = {"INSTALL.md", "install.py", f"{SKILL_NAME}/SKILL.md"}
    if not required.issubset(recorded):
        raise ValueError("Manifest does not include required package files.")
    source = package / SKILL_NAME
    if not source.is_dir() or source.is_symlink():
        raise ValueError("Missing skill directory or skill directory is a symbolic link.")
    actual = set()
    for item in source.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"Symbolic links are not allowed in the package: {item}")
        if item.is_file():
            actual.add(item.relative_to(package).as_posix())
    expected = {name for name in recorded if name.startswith(SKILL_NAME + "/")}
    if actual != expected:
        raise ValueError("Skill files differ from SHA256SUMS; extract a fresh copy of the package.")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", type=Path, default=Path.home() / ".copilot" / "skills",
                        help="Personal skills directory (default: ~/.copilot/skills)")
    args = parser.parse_args()
    try:
        source = verify_package(PACKAGE)
        destination = args.skills_dir.expanduser() / SKILL_NAME
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination already exists: {destination}. Back it up or move it before installing.")
        args.skills_dir.expanduser().mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
        print(f"Installed: {destination}")
        print("Install runtime dependencies and check the environment as described in INSTALL.md.")
        return 0
    except (OSError, ValueError, shutil.Error) as error:
        print(f"Installation failed: {error}", file=sys.stderr)
        print("If copying was interrupted, inspect the destination before retrying.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())