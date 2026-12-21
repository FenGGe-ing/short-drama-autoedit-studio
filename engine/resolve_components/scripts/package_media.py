#!/usr/bin/env python3
"""Package only explicitly requested, complete source files using SHA-256.

Input: {"files": [{"path": "clip.mp4", "role": "video"}]}
Relative paths are relative to the input manifest, never the current directory.
Output: <output>/media/<sha256>.<extension> and <output>/manifest.json.
With --preserve-names: media/<sha256>/<original_name>, suitable for folder relinking.
No media decoding, transcoding, directory scanning, or source modification occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any


PACKAGE_TYPE = "drama-auto-edit-media"
SCHEMA_VERSION = 1
CHUNK_SIZE = 1024 * 1024


class PackageError(Exception):
    """An explicit packaging error with a stable machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _same_file_or_path(left: Path, right: Path) -> bool:
    if left == right:
        return True
    try:
        return left.samefile(right)
    except (FileNotFoundError, OSError):
        return False


def _signature(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _fingerprint(path: Path) -> tuple[str, int, tuple[int, int, int, int]]:
    try:
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise PackageError("SOURCE_NOT_FILE", f"Not a regular file: {path}")
            digest = hashlib.sha256()
            total = 0
            while block := handle.read(CHUNK_SIZE):
                digest.update(block)
                total += len(block)
            after = os.fstat(handle.fileno())
        if _signature(before) != _signature(after) or total != before.st_size:
            raise PackageError("SOURCE_CHANGED", f"File changed while being read: {path}")
        if _signature(path.stat()) != _signature(after):
            raise PackageError("SOURCE_CHANGED", f"File was replaced while being read: {path}")
        return digest.hexdigest(), total, _signature(after)
    except FileNotFoundError as exc:
        raise PackageError("SOURCE_MISSING", f"Source file does not exist: {path}") from exc
    except IsADirectoryError as exc:
        raise PackageError("SOURCE_NOT_FILE", f"Not a regular file: {path}") from exc


def _verify_destination(path: Path, expected_hash: str, expected_size: int) -> None:
    if path.is_symlink():
        raise PackageError("UNSAFE_OUTPUT_PATH", f"Refusing a symbolic-link destination: {path}")
    if not path.is_file():
        raise PackageError("DESTINATION_INVALID", f"Destination is not a regular file: {path}")
    actual_hash, actual_size, _ = _fingerprint(path)
    if actual_size != expected_size or actual_hash != expected_hash:
        raise PackageError(
            "DESTINATION_MISMATCH",
            f"Existing packaged file failed size/SHA-256 verification; not overwritten: {path}",
        )


def _copy_verified(
    source: Path,
    destination: Path,
    expected_hash: str,
    expected_size: int,
    source_signature: tuple[int, int, int, int],
) -> str:
    """Copy to a sibling temporary file; expose the final name only when complete."""
    if destination.exists() or destination.is_symlink():
        _verify_destination(destination, expected_hash, expected_size)
        return "reused"
    temporary: Path | None = None
    try:
        with source.open("rb") as reader:
            if _signature(os.fstat(reader.fileno())) != source_signature:
                raise PackageError("SOURCE_CHANGED", f"Source changed before copying: {source}")
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".copy-", suffix=".tmp", dir=destination.parent, delete=False
            ) as writer:
                temporary = Path(writer.name)
                digest = hashlib.sha256()
                total = 0
                while block := reader.read(CHUNK_SIZE):
                    writer.write(block)
                    digest.update(block)
                    total += len(block)
                writer.flush()
                os.fsync(writer.fileno())
            if _signature(os.fstat(reader.fileno())) != source_signature:
                raise PackageError("SOURCE_CHANGED", f"Source changed during copying: {source}")
        if _signature(source.stat()) != source_signature:
            raise PackageError("SOURCE_CHANGED", f"Source was replaced during copying: {source}")
        if total != expected_size or digest.hexdigest() != expected_hash:
            raise PackageError("COPY_MISMATCH", f"Copied bytes did not match the source fingerprint: {source}")
        # Re-read the actual temporary file, not just the bytes supplied to write().
        _verify_destination(temporary, expected_hash, expected_size)
        if destination.exists() or destination.is_symlink():
            _verify_destination(destination, expected_hash, expected_size)
            return "reused"
        os.replace(temporary, destination)
        temporary = None
        _verify_destination(destination, expected_hash, expected_size)
        return "copied"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    if path.is_symlink():
        raise PackageError("UNSAFE_OUTPUT_PATH", f"Refusing a symbolic-link manifest: {path}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", prefix=".manifest-",
            suffix=".tmp", dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _previous_paths(output_manifest: Path, output: Path) -> dict[str, list[Path]]:
    """Read only our existing manifest; never scan the media library for matches."""
    if not output_manifest.exists():
        return {}
    try:
        document = json.loads(output_manifest.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise PackageError("EXISTING_MANIFEST_INVALID", f"Cannot safely read existing output manifest: {output_manifest}") from exc
    if not isinstance(document, dict) or document.get("package_type") != PACKAGE_TYPE or document.get("schema_version") != SCHEMA_VERSION:
        raise PackageError("EXISTING_MANIFEST_INVALID", f"Refusing to replace an unrelated manifest: {output_manifest}")
    if not isinstance(document.get("files"), list):
        raise PackageError("EXISTING_MANIFEST_INVALID", "Existing output manifest has no valid files array")
    mappings: dict[str, list[Path]] = {}
    for entry in document["files"]:
        if not isinstance(entry, dict):
            raise PackageError("EXISTING_MANIFEST_INVALID", "Invalid file entry in existing output manifest")
        digest = entry.get("sha256")
        relative = entry.get("relative_path")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(relative, str):
            raise PackageError("EXISTING_MANIFEST_INVALID", "Invalid hash/path in existing output manifest")
        candidate = output / relative
        if Path(relative).is_absolute() or candidate.is_symlink():
            raise PackageError("UNSAFE_OUTPUT_PATH", f"Unsafe previous destination: {relative}")
        resolved = candidate.resolve()
        if resolved != candidate:
            raise PackageError("UNSAFE_OUTPUT_PATH", f"Previous destination traverses a redirected directory: {relative}")
        candidate = resolved
        flat = candidate.parent == output / "media"
        named = candidate.parent == output / "media" / digest
        if not (flat or named):
            raise PackageError("UNSAFE_OUTPUT_PATH", f"Previous destination is outside the media directory: {relative}")
        if candidate not in mappings.setdefault(digest, []):
            mappings[digest].append(candidate)
    return mappings


def _alias_verified(canonical: Path, destination: Path, source: Path,
                    digest: str, size: int, signature: tuple[int, int, int, int]) -> tuple[str, str, bool]:
    """Publish another basename without another data allocation when supported."""
    if destination.exists() or destination.is_symlink():
        _verify_destination(destination, digest, size)
        linked = canonical.samefile(destination)
        return "reused", "existing_hardlink" if linked else "existing_copy", not linked
    try:
        # Linking an already complete, verified file publishes no partial bytes.
        os.link(canonical, destination)
    except OSError:
        disposition = _copy_verified(source, destination, digest, size, signature)
        linked = canonical.samefile(destination)
        return disposition, "existing_hardlink" if linked else "copy_fallback", not linked
    _verify_destination(destination, digest, size)
    return "deduplicated", "hardlink", False


def package_media(input_manifest: str | Path, output_directory: str | Path,
                  *, preserve_names: bool = False) -> dict[str, Any]:
    """Return and persist the full result. Per-file failures yield success=False.

    Invalid requests and unsafe path configurations raise PackageError before
    copying anything. Existing corrupt packaged files are reported, not replaced.
    """
    input_path = Path(input_manifest).expanduser().resolve()
    output = Path(output_directory).expanduser().resolve()
    media = output / "media"
    result_path = output / "manifest.json"
    if output.exists() and not output.is_dir():
        raise PackageError("UNSAFE_OUTPUT_PATH", f"Output is not a directory: {output}")
    if media.is_symlink() or media.resolve() != media or (media.exists() and not media.is_dir()):
        raise PackageError("UNSAFE_OUTPUT_PATH", f"Media destination is not a normal directory: {media}")
    if result_path.is_symlink() or _same_file_or_path(input_path, result_path):
        raise PackageError("UNSAFE_OUTPUT_PATH", "Output manifest would overwrite the input manifest or a symbolic link")
    if _within(input_path, media) or _within(output, input_path):
        raise PackageError("UNSAFE_OUTPUT_PATH", "Input manifest overlaps the media destination or output directory path")
    try:
        request = json.loads(input_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise PackageError("INPUT_MANIFEST_INVALID", f"Cannot read input manifest: {input_path}: {exc}") from exc
    if not isinstance(request, dict) or not isinstance(request.get("files"), list):
        raise PackageError("INPUT_MANIFEST_INVALID", 'Input must contain a "files" array')

    inputs = []
    for index, entry in enumerate(request["files"]):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"].strip():
            raise PackageError("INPUT_MANIFEST_INVALID", f"files[{index}] requires a non-empty path string")
        if "role" in entry and not isinstance(entry["role"], str):
            raise PackageError("INPUT_MANIFEST_INVALID", f"files[{index}].role must be a string")
        source = Path(entry["path"]).expanduser()
        source = (input_path.parent / source).resolve() if not source.is_absolute() else source.resolve()
        if _within(source, media) or _within(output, source) or _same_file_or_path(source, result_path):
            raise PackageError("UNSAFE_OUTPUT_PATH", f"Source overlaps a generated output path: {source}")
        inputs.append((index, entry, source))

    previous = _previous_paths(result_path, output)
    output.mkdir(parents=True, exist_ok=True)
    media.mkdir(exist_ok=True)
    result: dict[str, Any] = {
        "package_type": PACKAGE_TYPE,
        "schema_version": SCHEMA_VERSION,
        "success": False,
        "status": "failed",
        "input_manifest": str(input_path),
        "output_directory": str(output),
        "media_directory": str(media),
        "manifest_path": str(result_path),
        "preserve_names": preserve_names,
        "requested_file_count": len(inputs),
        "files": [],
        "errors": [],
    }
    completed: dict[str, tuple[Path, int]] = {}
    stored_paths: dict[Path, dict[str, Any]] = {}
    copied = reused = hardlinked = 0
    for index, entry, source in inputs:
        try:
            if source.is_dir():
                raise PackageError("SOURCE_NOT_FILE", f"Directories are not expanded: {source}")
            digest, size, signature = _fingerprint(source)
            if preserve_names:
                destination = media / digest / source.name
                parent = destination.parent
                if parent.resolve() != parent or parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                    raise PackageError("UNSAFE_OUTPUT_PATH", f"Hash directory is redirected or not a directory: {parent}")
                parent.mkdir(exist_ok=True)
                if destination in stored_paths:
                    disposition = "deduplicated"
                    storage = stored_paths[destination]
                else:
                    canonical = completed.get(digest)
                    if canonical is not None and canonical[1] != size:
                        raise PackageError("CONTENT_COLLISION", "Equal SHA-256 hashes have conflicting file sizes")
                    # Mode migration can reuse a previous flat package without
                    # deleting its older filenames or allocating the bytes again.
                    if canonical is None and not destination.exists():
                        for old_path in previous.get(digest, []):
                            if old_path.exists():
                                _verify_destination(old_path, digest, size)
                                canonical = (old_path, size)
                                break
                    if canonical is not None:
                        disposition, method, duplicate = _alias_verified(canonical[0], destination, source, digest, size, signature)
                    else:
                        disposition = _copy_verified(source, destination, digest, size, signature)
                        method, duplicate = disposition, False
                    storage = {"storage_method": method, "storage_duplicate": duplicate}
                    stored_paths[destination] = storage
                    copied += disposition == "copied"
                    reused += disposition == "reused"
                    hardlinked += method == "hardlink"
                completed.setdefault(digest, (destination, size))
            elif digest in completed:
                destination, packaged_size = completed[digest]
                if size != packaged_size:
                    raise PackageError("CONTENT_COLLISION", "Equal SHA-256 hashes have conflicting file sizes")
                disposition = "deduplicated"
                storage = stored_paths[destination]
            else:
                suffix = source.suffix.lower()
                if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
                    suffix = ".bin"
                destination = next((x for x in previous.get(digest, []) if x.parent == media), media / f"{digest}{suffix}")
                # Hash-addressed names avoid collisions between same-named originals.
                disposition = _copy_verified(source, destination, digest, size, signature)
                completed[digest] = (destination, size)
                copied += disposition == "copied"
                reused += disposition == "reused"
                storage = {"storage_method": disposition, "storage_duplicate": False}
                stored_paths[destination] = storage
            result["files"].append({
                "request_index": index,
                "source_input": entry["path"],
                "source_path": str(source),
                "original_name": source.name,
                "packaged_path": str(destination),
                "relative_path": destination.relative_to(output).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "role": entry.get("role", "unspecified"),
                "disposition": disposition,
                **storage,
            })
        except (PackageError, OSError) as exc:
            result["errors"].append({
                "request_index": index, "source_input": entry["path"], "source_path": str(source),
                "code": exc.code if isinstance(exc, PackageError) else "FILE_IO_ERROR",
                "message": str(exc),
            })
    result.update({
        "success": not result["errors"],
        "status": "complete" if not result["errors"] else "failed",
        "packaged_file_count": len(result["files"]),
        "unique_content_count": len(completed),
        "copied_count": copied,
        "reused_count": reused,
        "deduplicated_count": len(result["files"]) - len(completed),
        "stored_path_count": len(stored_paths),
        "hardlinked_count": hardlinked,
        "storage_duplicate_count": sum(value["storage_duplicate"] for value in stored_paths.values()),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    _atomic_json(result_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Input JSON containing files[{path, role?}]")
    parser.add_argument("--output", required=True, help="Package root; writes media/ and manifest.json")
    parser.add_argument("--preserve-names", action="store_true", help="Keep each basename in media/<sha256>/; aliases use hardlinks when supported")
    args = parser.parse_args(argv)
    try:
        result = package_media(args.manifest, args.output, preserve_names=args.preserve_names)
    except (PackageError, OSError, ValueError) as exc:
        print(json.dumps({"success": False, "status": "failed", "error": {
            "code": exc.code if isinstance(exc, PackageError) else "PACKAGE_IO_ERROR", "message": str(exc),
        }}, ensure_ascii=True), file=sys.stderr)
        return 2
    fields = ("success", "status", "manifest_path", "requested_file_count", "packaged_file_count",
              "unique_content_count", "copied_count", "reused_count", "deduplicated_count", "preserve_names",
              "stored_path_count", "hardlinked_count", "storage_duplicate_count", "errors")
    print(json.dumps({key: result[key] for key in fields}, ensure_ascii=True))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
