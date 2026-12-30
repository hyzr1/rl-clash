from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping
SCHEMA = 'cr-battle-abi-gate.v1'
REQUIRED_FLAGS = ('resource_tables_verified', 'battle_created', 'reset_verified', 'step_verified', 'observe_verified', 'terminal_verified', 'determinism_verified')

@dataclass(frozen=True)
class AbiGateDecision:
    accepted: bool
    reasons: tuple[str, ...]
    identity_match: bool
    evidence: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {'accepted': self.accepted, 'reasons': list(self.reasons), 'identity_match': self.identity_match, 'evidence': dict(self.evidence)}

def _read(path: str | Path) -> Mapping[str, Any]:
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, Mapping):
        raise ValueError(f'report must be a JSON object: {path}')
    return value

def _manifest_identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    package = manifest.get('package') if isinstance(manifest.get('package'), Mapping) else {}
    official = manifest.get('official') if isinstance(manifest.get('official'), Mapping) else {}
    identity = manifest.get('identity') if isinstance(manifest.get('identity'), Mapping) else {}
    if identity:
        return dict(identity)
    return {'package': package.get('name'), 'version_code': package.get('version_code'), 'resource_version': package.get('resource_version'), 'abi': package.get('abi'), 'libg_sha256': official.get('libg_sha256'), 'resource_sha256': official.get('resource_sha256')}

def _attestation_identity(attestation: Mapping[str, Any]) -> dict[str, Any]:
    raw = attestation.get('build')
    return dict(raw) if isinstance(raw, Mapping) else {}

def _truthy(mapping: Mapping[str, Any], key: str) -> bool:
    value = mapping.get(key)
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.casefold() in {'verified', 'ok', 'passed', 'true'}

def validate_battle_abi(manifest: Mapping[str, Any], attestation: Mapping[str, Any], *, lifecycle: Mapping[str, Any] | None=None, inventory: Mapping[str, Any] | None=None) -> AbiGateDecision:
    reasons: list[str] = []
    expected = _manifest_identity(manifest)
    actual = _attestation_identity(attestation)
    identity_fields = ('package', 'version_code', 'resource_version', 'abi', 'libg_sha256', 'resource_sha256')
    identity_match = bool(expected) and all((expected.get(k) == actual.get(k) for k in identity_fields))
    if not identity_match:
        reasons.append('build_identity_mismatch')
    status = attestation.get('status')
    if status not in {'verified', 'official_attested', 'native_attested'}:
        reasons.append('attestation_status_not_verified')
    if attestation.get('callable_abi') in (None, '', False):
        reasons.append('callable_abi_missing')
    if attestation.get('safe_to_invoke') is not True:
        reasons.append('safe_to_invoke_false')
    for key in REQUIRED_FLAGS:
        if not _truthy(attestation, key):
            reasons.append(f'{key}_false')
    unresolved = attestation.get('unresolved_initializer_count')
    if unresolved not in (None, 0):
        reasons.append('unresolved_initializers_present')
    if attestation.get('blocking_reasons'):
        reasons.append('attestation_blocking_reasons_present')
    if lifecycle is None:
        reasons.append('apk_lifecycle_evidence_missing')
    elif lifecycle.get('status') != 'ok':
        reasons.append('apk_lifecycle_validation_failed')
    if inventory is None:
        reasons.append('native_inventory_evidence_missing')
    else:
        findings = inventory.get('findings') if isinstance(inventory.get('findings'), Mapping) else inventory
        if findings.get('battle_reset_step_observe_terminal_verified') is not True:
            reasons.append('native_inventory_battle_abi_unverified')
    evidence = {key: attestation.get(key) for key in REQUIRED_FLAGS}
    evidence.update({'status': status, 'callable_abi': attestation.get('callable_abi'), 'safe_to_invoke': attestation.get('safe_to_invoke')})
    return AbiGateDecision(not reasons, tuple(dict.fromkeys(reasons)), identity_match, evidence)

def validate_battle_abi_files(manifest_path: str | Path, attestation_path: str | Path, *, lifecycle_path: str | Path | None=None, inventory_path: str | Path | None=None) -> dict[str, Any]:
    manifest = _read(manifest_path)
    attestation = _read(attestation_path)
    lifecycle = _read(lifecycle_path) if lifecycle_path else None
    inventory = _read(inventory_path) if inventory_path else None
    decision = validate_battle_abi(manifest, attestation, lifecycle=lifecycle, inventory=inventory)
    return {'schema': SCHEMA, 'manifest': str(manifest_path), 'attestation': str(attestation_path), 'lifecycle': str(lifecycle_path) if lifecycle_path else None, 'inventory': str(inventory_path) if inventory_path else None, **decision.to_dict(), 'native_calls': 0, 'game_inputs_sent': 0, 'training_admissible': decision.accepted}
__all__ = ['AbiGateDecision', 'REQUIRED_FLAGS', 'SCHEMA', 'validate_battle_abi', 'validate_battle_abi_files']
