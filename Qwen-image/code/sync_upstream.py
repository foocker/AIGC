"""Fetch or verify pinned source repositories without installing dependencies."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent


def canonical_remote(value: str) -> str:
    """Treat GitHub HTTPS and SSH transports as the same repository."""
    if value.startswith("git@github.com:"):
        value = "https://github.com/" + value.removeprefix("git@github.com:")
    parsed = urlsplit(value)
    if parsed.hostname == "github.com":
        return "github.com/" + parsed.path.strip("/").removesuffix(".git").lower()
    return value.rstrip("/").removesuffix(".git")


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env=env,
    )


def synchronize_source(entry: dict, check_only: bool) -> dict:
    revision = entry["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The lock file must contain a complete 40-character commit.")
    relative = Path(entry["checkout"])
    if relative.is_absolute():
        raise ValueError("The checkout path must be relative to this directory.")
    repo = (HERE / relative).resolve()
    # Reference repositories may be siblings of code/, but must remain inside
    # Qwen-image/. No checkout may resolve to that project root itself.
    project_root = HERE.parent
    repo.relative_to(project_root)
    if repo == project_root:
        raise ValueError("The checkout cannot be the project root.")

    if not (repo / ".git").exists():
        if check_only:
            raise RuntimeError(f"Source is not present: {repo}")
        if repo.exists() and any(repo.iterdir()):
            raise RuntimeError(f"Refusing to use a non-empty non-repository directory: {repo}")
        repo.mkdir(parents=True, exist_ok=True)
        git(repo, "init")
        git(repo, "config", "core.longpaths", "true")
        git(repo, "config", "core.autocrlf", "false")
        git(repo, "remote", "add", "origin", entry["url"])

    top = Path(git(repo, "rev-parse", "--show-toplevel").stdout.strip()).resolve()
    if top != repo:
        raise RuntimeError("The checkout is not an independent repository.")
    origin = git(repo, "remote", "get-url", "origin").stdout.strip()
    if canonical_remote(origin) != canonical_remote(entry["url"]):
        raise RuntimeError(f"Unexpected origin; refusing to change it: {origin}")
    status = git(repo, "status", "--porcelain").stdout.strip()
    if status:
        raise RuntimeError("Upstream has local changes; preserve them before syncing.\n" + status)

    head_result = git(repo, "rev-parse", "--verify", "HEAD", check=False)
    head = head_result.stdout.strip() if head_result.returncode == 0 else None
    if head != revision:
        if check_only:
            raise RuntimeError(f"Revision differs: expected {revision}, found {head}")
        present = git(repo, "cat-file", "-e", revision + "^{commit}", check=False)
        if present.returncode != 0:
            print(f"Fetching pinned revision {revision} ...", flush=True)
            git(repo, "-c", "submodule.recurse=false", "fetch", "--no-tags", "--depth=1", "origin", revision)
        git(repo, "-c", "submodule.recurse=false", "checkout", "--detach", revision)

    missing = [name for name in entry["required_paths"] if not (repo / name).exists()]
    if missing:
        raise RuntimeError("Missing required source paths: " + ", ".join(missing))

    head = git(repo, "rev-parse", "HEAD").stdout.strip()
    if head != revision or git(repo, "status", "--porcelain").stdout.strip():
        raise RuntimeError("Post-sync source verification failed.")
    modules = git(repo, "submodule", "status", check=False)
    if modules.returncode != 0:
        raise RuntimeError("Cannot inspect submodule state.\n" + modules.stderr)
    module_lines = modules.stdout.splitlines()
    if any(line.startswith(("+", "U")) for line in module_lines):
        raise RuntimeError("An initialized submodule differs from its pinned commit.")

    return {
        "name": entry["name"],
        "repository": str(repo),
        "revision": head,
        "clean": True,
        "shallow": git(repo, "rev-parse", "--is-shallow-repository").stdout.strip() == "true",
        "required_paths": "present",
        "submodules": module_lines,
        "scope": "Source checkout only; dependencies, model weights and datasets are not installed.",
    }


def synchronize(check_only: bool) -> dict:
    lock = json.loads((HERE / "upstream.lock.json").read_text(encoding="utf-8"))
    entries = [lock["source"], *lock.get("reference_sources", [])]
    return {"sources": [synchronize_source(entry, check_only) for entry in entries]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local source without fetching or changing files.")
    options = parser.parse_args()
    try:
        result = synchronize(options.check)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except subprocess.CalledProcessError as exc:
        print(exc.stderr or exc.stdout or str(exc), file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
