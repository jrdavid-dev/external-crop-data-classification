"""Relocate standalone collector metadata while preserving collection identities."""

import base64
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile


def _write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        temporary = Path(stream.name)
    os.replace(temporary, path)


def relocate(workspace):
    """Rewrite workspace-local paths and dependent checksums before resuming."""
    workspace = Path(workspace).resolve()
    marker = workspace / "workspace_location.json"
    journal = workspace / "relocation_pending.json"
    if journal.exists():
        pending = json.loads(journal.read_text())
        if pending["workspace"] != str(workspace):
            raise ValueError("Finish the interrupted relocation at its current location before moving again")
        for relative, encoded in pending["files"].items():
            _write(workspace / relative, base64.b64decode(encoded))
        _write(marker, (json.dumps({"workspace": str(workspace)}) + "\n").encode())
        journal.unlink()
    files = [p for folder in ("data", "pipeline_outputs") for p in (workspace / folder).rglob("*")
             if p.is_file() and not p.is_symlink() and p.suffix in {".json", ".csv"}]
    settings = workspace / "settings.local.json"
    if settings.is_file():
        files.append(settings)
    original = {p: p.read_bytes() for p in files}
    old_roots = set()
    if marker.exists():
        old_roots.add(json.loads(marker.read_text())["workspace"])
    # Supports working folders created before location markers were introduced.
    def discover(value):
        if isinstance(value, dict):
            for item in value.values():
                discover(item)
        elif isinstance(value, list):
            for item in value:
                discover(item)
        elif isinstance(value, str):
            normalized = value.replace("\\", "/")
            for fragment in ("/data/pipeline_workspace/", "/pipeline_outputs/"):
                if fragment in normalized:
                    old_roots.add(normalized.split(fragment)[0])
    for path, data in original.items():
        if path.suffix == ".json":
            discover(json.loads(data))
    old_roots.discard(str(workspace))
    old_roots.discard("")
    if old_roots:
        # Refuse custom external storage rather than silently leaving it on the sender.
        if settings.exists():
            config = json.loads(settings.read_text())
            for key in ("report_root", "annual_archive_root"):
                value = str(config.get(key, ""))
                if (Path(value).is_absolute() or PureWindowsPath(value).is_absolute()) and not any(
                    value.replace("\\", "/").startswith(root + "/") for root in old_roots | {str(workspace)}
                ):
                    raise ValueError(f"Copy external storage into the working folder and configure {key}")
        changed = {}
        def replace(value):
            if isinstance(value, dict):
                return {replace(k): replace(v) for k, v in value.items()}
            if isinstance(value, list):
                return [replace(v) for v in value]
            if isinstance(value, str):
                normalized = value.replace("\\", "/")
                for root in sorted(old_roots, key=len, reverse=True):
                    if normalized == root or normalized.startswith(root + "/"):
                        return str(workspace) + normalized[len(root):]
            return value
        for path, data in original.items():
            if path.suffix == ".json":
                updated = replace(json.loads(data))
                if updated != json.loads(data):
                    changed[path] = (json.dumps(updated, indent=2) + "\n").encode()
            else:
                text = data.decode()
                for root in old_roots:
                    text = text.replace(root + "/", str(workspace) + "/")
                if text.encode() != data:
                    changed[path] = text.encode()
        # Update receipts which checksum relocated metadata, without changing imagery bytes.
        for _ in range(30):
            replacements = {hashlib.sha256(original[p]).hexdigest(): hashlib.sha256(v).hexdigest()
                            for p, v in changed.items()}
            result = {}
            for path, data in original.items():
                text = changed.get(path, data).decode()
                for old, new in replacements.items():
                    text = text.replace(old, new)
                if text.encode() != data:
                    result[path] = text.encode()
            if result == changed:
                break
            changed = result
        else:
            raise ValueError("Metadata checksum dependencies did not converge")
        backup = workspace / "relocation_backups" / hashlib.sha256(
            json.dumps(sorted(old_roots)).encode()).hexdigest()[:12]
        for path in changed:
            saved = backup / path.relative_to(workspace)
            saved.parent.mkdir(parents=True, exist_ok=True)
            if not saved.exists():
                saved.write_bytes(original[path])
        _write(journal, json.dumps({
            "workspace": str(workspace),
            "files": {str(p.relative_to(workspace)): base64.b64encode(v).decode()
                      for p, v in changed.items()},
        }).encode())
        for path, data in changed.items():
            _write(path, data)
        print(f"Relocated {len(changed)} metadata files. Originals saved in {backup}")
    _write(marker, (json.dumps({"workspace": str(workspace)}) + "\n").encode())

    if journal.exists():
        journal.unlink()
