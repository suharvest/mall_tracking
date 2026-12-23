#!/usr/bin/env python3
"""Download and SHA256-verify MallFlow model artifacts with explicit license gating.

Uses Python standard library only so it runs inside slim Jetson/RKNN runtime
containers without PyTorch or Ultralytics installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = _REPO_ROOT / "configs" / "models_manifest.json"
DEFAULT_MODELS_DIR = _REPO_ROOT / "models"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ALLOWED_URL_SCHEMES = ("https://", "http://")


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError(f"Invalid manifest structure: {manifest_path}")
    return data


def _safe_target_path(models_dir: Path, rel_target: str) -> Path:
    if not rel_target or Path(rel_target).is_absolute():
        raise ValueError(f"Unsafe target_path in manifest: {rel_target!r}")
    root = models_dir.resolve()
    dest = (root / rel_target).resolve()
    try:
        dest.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"target_path escapes models_dir: {rel_target!r}") from exc
    return dest


def select_entries(
    manifest: Dict[str, Any],
    board: Optional[str] = None,
    model_ids: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    wanted_ids = set(model_ids or ())
    selected: List[Dict[str, Any]] = []
    for entry in manifest.get("models", []):
        if not isinstance(entry, dict):
            continue
        if wanted_ids and entry.get("id") not in wanted_ids:
            continue
        if board and board not in (entry.get("boards") or []):
            continue
        selected.append(entry)
    return selected


def verify_entry(entry: Dict[str, Any], models_dir: Path) -> Tuple[bool, str]:
    """Fail-closed verification of a manifest model entry."""
    model_id = str(entry.get("id") or "<unknown>")
    rel_target = str(entry.get("target_path") or "")
    expected_sha = entry.get("sha256")
    expected_bytes = entry.get("bytes")
    try:
        dest = _safe_target_path(models_dir, rel_target)
    except ValueError as exc:
        return False, f"{model_id}: {exc}"

    build_output = entry.get("build_output")
    if build_output:
        try:
            built_path = _safe_target_path(models_dir, str(build_output))
        except ValueError as exc:
            return False, f"{model_id}: {exc}"
        if built_path.is_file() and not dest.is_file():
            return True, f"{model_id}: prebuilt runtime engine present at {build_output}"

    if not dest.is_file():
        return False, f"{model_id}: missing file {dest}"

    if not isinstance(expected_sha, str) or not _SHA256_RE.match(expected_sha):
        return False, (
            f"{model_id}: unpinned sha256 in manifest (supply a pinned commercial "
            f"manifest via --manifest before verifying)"
        )

    if isinstance(expected_bytes, int) and dest.stat().st_size != expected_bytes:
        return False, (
            f"{model_id}: size mismatch (expected {expected_bytes}, got {dest.stat().st_size})"
        )

    actual_sha = compute_sha256(dest)
    if actual_sha.lower() != expected_sha.lower():
        return False, (
            f"{model_id}: sha256 mismatch (expected {expected_sha}, got {actual_sha})"
        )
    return True, f"{model_id}: OK ({dest})"


def is_entry_commercial_allowed(entry: Dict[str, Any]) -> bool:
    """Return True only when both commercial_use and commercial_redistributable allow commercial distribution."""
    if entry.get("commercial_use") is not True:
        return False
    if "commercial_redistributable" in entry and entry.get("commercial_redistributable") is not True:
        return False
    return True


def _resolve_download_url(entry: Dict[str, Any], base_url: Optional[str] = None) -> Optional[str]:
    if base_url:
        base = base_url.rstrip("/")
        rel = entry.get("artifact_file") or entry.get("target_path")
        if isinstance(rel, str) and rel.strip():
            return f"{base}/{rel.lstrip('/')}"
    url = entry.get("url")
    return url if isinstance(url, str) else None


def download_entry(
    entry: Dict[str, Any],
    models_dir: Path,
    *,
    accept_noncommercial: bool = False,
    base_url: Optional[str] = None,
    timeout: float = 120.0,
) -> Tuple[bool, str]:
    """Atomically download and SHA256-verify a model entry."""
    model_id = str(entry.get("id") or "<unknown>")
    commercial_ok = is_entry_commercial_allowed(entry)
    if not commercial_ok and not accept_noncommercial:
        return False, (
            f"{model_id}: blocked by license gate (commercial_use={entry.get('commercial_use')}, "
            f"commercial_redistributable={entry.get('commercial_redistributable')}, "
            f"weights_license={entry.get('weights_license')!r}, "
            f"dataset_license={entry.get('dataset_license')!r}). "
            "Pass --accept-noncommercial-licenses only for non-commercial evaluation or if you hold a commercial license."
        )

    url = _resolve_download_url(entry, base_url=base_url)
    expected_sha = entry.get("sha256")
    expected_bytes = entry.get("bytes")
    if not isinstance(url, str) or not url.startswith(_ALLOWED_URL_SCHEMES):
        return False, (
            f"{model_id}: no downloadable URL configured in manifest "
            f"(status={entry.get('status')!r}); provide a hosted commercial manifest via --manifest or --base-url."
        )
    if not isinstance(expected_sha, str) or not _SHA256_RE.match(expected_sha):
        return False, f"{model_id}: refusing to download without a pinned 64-hex sha256 in manifest"

    dest = _safe_target_path(models_dir, str(entry.get("target_path") or ""))
    if dest.is_file():
        ok, msg = verify_entry(entry, models_dir)
        if ok:
            return True, f"{model_id}: already verified ({dest})"

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        hasher = hashlib.sha256()
        total_bytes = 0
        with os.fdopen(fd, "wb") as out_f:
            req = urllib.request.Request(url, headers={"User-Agent": "mallflow-model-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
            out_f.flush()
            os.fsync(out_f.fileno())

        if isinstance(expected_bytes, int) and total_bytes != expected_bytes:
            raise ValueError(
                f"downloaded size mismatch for {model_id}: expected {expected_bytes}, got {total_bytes}"
            )
        actual_sha = hasher.hexdigest()
        if actual_sha.lower() != expected_sha.lower():
            raise ValueError(
                f"sha256 mismatch for {model_id}: expected {expected_sha}, got {actual_sha}"
            )
        os.replace(tmp_path, dest)
        return True, f"{model_id}: downloaded and verified ({dest}, {total_bytes} bytes)"
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return False, f"{model_id}: download failed: {exc}"


def format_listing(entries: List[Dict[str, Any]]) -> str:
    lines = [
        "ID | Boards | Target | Commercial | Redistributable | OwnerApproved | Status | Weights License | Dataset License | SHA256"
    ]
    for e in entries:
        boards = ",".join(e.get("boards") or [])
        sha = e.get("sha256") or "UNPINNED"
        if len(sha) > 16 and sha != "UNPINNED":
            sha = sha[:12] + "..."
        owner_approved = e.get("owner_approved", False)
        lines.append(
            f"{e.get('id')} | {boards} | {e.get('target_path')} | "
            f"{e.get('commercial_use')} | {e.get('commercial_redistributable', e.get('commercial_use'))} | "
            f"{owner_approved} | {e.get('status')} | {e.get('weights_license')} | {e.get('dataset_license')} | {sha}"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify or download MallFlow models with SHA256 and license checks."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--board", type=str, default=None, help="Filter by board (e.g. jetson_orin_compliant, rk3576_compliant, rk3588_compliant)")
    parser.add_argument("--model-id", action="append", default=[], help="Filter by specific model id (repeatable)")
    parser.add_argument("--base-url", type=str, default=None, help="Override base HTTP(S) URL for artifact staging/mirror testing (SHA256 still enforced)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="Print manifest entries and license status")
    mode.add_argument("--verify", action="store_true", help="Verify local model files match pinned SHA256s")
    mode.add_argument("--download", action="store_true", help="Download and SHA256-verify model files")
    parser.add_argument(
        "--accept-noncommercial-licenses",
        action="store_true",
        help="Explicitly acknowledge AGPL-3.0 / research-only weights when downloading",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    entries = select_entries(manifest, board=args.board, model_ids=args.model_id)
    if not entries:
        print(f"No matching models in {args.manifest} for board={args.board!r}", file=sys.stderr)
        return 2

    if args.list:
        print(format_listing(entries))
        return 0

    all_ok = True
    for entry in entries:
        if args.verify:
            ok, msg = verify_entry(entry, args.models_dir)
        else:
            ok, msg = download_entry(
                entry,
                args.models_dir,
                accept_noncommercial=args.accept_noncommercial_licenses,
                base_url=args.base_url,
            )
        stream = sys.stdout if ok else sys.stderr
        print(msg, file=stream)
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
