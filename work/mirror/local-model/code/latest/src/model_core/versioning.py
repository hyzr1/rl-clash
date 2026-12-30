from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping
SCHEMA = 'cr-build-snapshot.v1'
DIFF_SCHEMA = 'cr-build-diff.v1'

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')

def _hash_files(root: Path) -> tuple[dict[str, dict[str, Any]], str]:
    entries: dict[str, dict[str, Any]] = {}
    for path in sorted((item for item in root.rglob('*') if item.is_file())):
        relative = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        entries[relative] = {'sha256': digest, 'size': path.stat().st_size}
    aggregate = hashlib.sha256(_canonical_bytes(entries)).hexdigest()
    return (entries, aggregate)

def _identity_from_probe(probe: Mapping[str, Any]) -> dict[str, Any]:
    package = probe.get('package') if isinstance(probe.get('package'), Mapping) else {}
    libg = probe.get('libg') if isinstance(probe.get('libg'), Mapping) else {}
    resources = probe.get('resources') if isinstance(probe.get('resources'), Mapping) else {}
    return {'package': str(package.get('name') or 'com.supercell.clashroyale'), 'version_code': package.get('version_code'), 'version_name': package.get('version_name'), 'resource_version': resources.get('version'), 'abi': package.get('primary_cpu_abi'), 'libg_sha256': str(libg.get('sha256') or ''), 'resource_sha256': resources.get('sha')}

def _safe_version_key(identity: Mapping[str, Any]) -> str:
    native_tag = str(identity.get('libg_sha256') or 'unknown')[:12]
    resource_tag = str(identity.get('resource_sha256') or 'unknown')[:12]
    raw = f"{identity.get('version_code') or 'unknown'}-{identity.get('resource_version') or 'unknown'}-{native_tag}-{resource_tag}"
    return re.sub('[^A-Za-z0-9_.-]+', '_', raw)

def _catalog_summary(decoded_root: Path | None, registry_path: Path | None) -> dict[str, Any] | None:
    if registry_path is None and decoded_root is not None:
        candidate = decoded_root.parent / 'card_registry.json'
        if candidate.exists():
            registry_path = candidate
    summary: dict[str, Any] = {}
    if decoded_root is not None:
        summary['csv_count'] = len(list(decoded_root.rglob('*.csv')))
        summary['toml_count'] = len(list(decoded_root.rglob('*.toml')))
    if registry_path is not None and registry_path.exists():
        summary['registry'] = {'path': str(registry_path), 'sha256': sha256_file(registry_path)}
        try:
            value = json.loads(registry_path.read_text(encoding='utf-8'))
            summary['card_count'] = len(value) if isinstance(value, list) else len(value.get('cards', [])) if isinstance(value, Mapping) and isinstance(value.get('cards'), list) else None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            summary['card_count'] = None
    return summary or None

def build_snapshot(probe: Mapping[str, Any], *, probe_path: str | Path | None=None, decoded_root: str | Path | None=None, native_library: str | Path | None=None, apk_paths: list[str | Path] | None=None, registry_path: str | Path | None=None) -> dict[str, Any]:
    identity = _identity_from_probe(probe)
    decoded = Path(decoded_root) if decoded_root is not None else None
    resources: dict[str, Any] = {'probe_sha256': sha256_file(probe_path) if probe_path is not None else None, 'probe_report': str(probe_path) if probe_path is not None else None, 'declared_sha256': identity.get('resource_sha256')}
    if decoded is not None:
        if not decoded.is_dir():
            raise ValueError(f'decoded root is not a directory: {decoded}')
        files, aggregate = _hash_files(decoded)
        resources.update({'root': str(decoded), 'file_count': len(files), 'aggregate_sha256': aggregate, 'files': files})
    native: dict[str, Any] | None = None
    if native_library is not None:
        path = Path(native_library)
        if not path.is_file():
            raise ValueError(f'native library is not a file: {path}')
        native = {'path': str(path), 'sha256': sha256_file(path), 'declared_sha256': identity.get('libg_sha256')}
    apks = []
    for value in apk_paths or []:
        path = Path(value)
        if not path.is_file():
            raise ValueError(f'APK is not a file: {path}')
        apks.append({'path': str(path), 'sha256': sha256_file(path), 'size': path.stat().st_size})
    snapshot: dict[str, Any] = {'schema': SCHEMA, 'captured_utc': datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z'), 'build_key': _safe_version_key(identity), 'identity': identity, 'resources': resources, 'native': native, 'apks': apks, 'catalog': _catalog_summary(decoded, Path(registry_path) if registry_path is not None else None), 'sync': {'status': 'pending_revalidation', 'training_admissible': False, 'parity_status': 'unverified', 'requires_native_differential': True}}
    return snapshot

def compare_snapshots(current: Mapping[str, Any], baseline: Mapping[str, Any] | None) -> dict[str, Any]:
    current_identity = current.get('identity') if isinstance(current.get('identity'), Mapping) else {}
    if baseline is None:
        status = 'initial_snapshot'
        changed: list[str] = []
        baseline_identity: Mapping[str, Any] = {}
    else:
        baseline_identity = baseline.get('identity') if isinstance(baseline.get('identity'), Mapping) else {}
        changed = [field for field in ('package', 'version_code', 'resource_version', 'abi', 'libg_sha256', 'resource_sha256') if current_identity.get(field) != baseline_identity.get(field)]
        current_resources = current.get('resources') if isinstance(current.get('resources'), Mapping) else {}
        baseline_resources = baseline.get('resources') if isinstance(baseline.get('resources'), Mapping) else {}
        current_native = current.get('native') if isinstance(current.get('native'), Mapping) else {}
        baseline_native = baseline.get('native') if isinstance(baseline.get('native'), Mapping) else {}
        if current_resources.get('aggregate_sha256') != baseline_resources.get('aggregate_sha256') and 'decoded_resources' not in changed:
            changed.append('decoded_resources')
        if current_native.get('sha256') != baseline_native.get('sha256') and 'native_library' not in changed:
            changed.append('native_library')
        if changed:
            status = 'new_build' if any((field in changed for field in ('version_code', 'resource_version', 'libg_sha256', 'resource_sha256', 'abi'))) else 'artifacts_changed'
        else:
            status = 'same_build'
    return {'schema': DIFF_SCHEMA, 'status': status, 'sync_required': status != 'same_build', 'requires_revalidation': status != 'same_build' or current.get('sync', {}).get('status') != 'validated', 'training_admissible': False, 'changed_fields': changed, 'baseline_identity': dict(baseline_identity), 'current_identity': dict(current_identity)}
__all__ = ['DIFF_SCHEMA', 'SCHEMA', 'build_snapshot', 'compare_snapshots', 'sha256_file']
