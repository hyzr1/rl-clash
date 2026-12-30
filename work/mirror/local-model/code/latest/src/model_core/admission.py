from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping
from .headless import BuildIdentity
OFFICIAL_PARITY_STATUSES = frozenset({'official', 'official_attested', 'native_attested', 'official_hash_loaded'})
PROVENANCE_SCHEMA = 'cr-training-provenance.v1'

def provenance_envelope(*, identity: Mapping[str, Any], training_admissible: bool, parity_status: str, admission_status: str | None=None) -> dict[str, Any]:
    return {'schema': PROVENANCE_SCHEMA, 'training_admissible': bool(training_admissible), 'parity_status': str(parity_status), 'admission_status': admission_status or ('admitted' if training_admissible else 'reconstruction_only'), 'build_identity': dict(identity)}

@dataclass(frozen=True)
class AdmissionDecision:
    accepted: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {'accepted': self.accepted, 'reasons': list(self.reasons)}

def _identity_from_manifest(manifest: Mapping[str, Any]) -> BuildIdentity | None:
    provenance = manifest.get('provenance')
    if isinstance(provenance, Mapping):
        raw = provenance.get('build_identity')
        if isinstance(raw, Mapping):
            return BuildIdentity.from_mapping(raw)
    raw = manifest.get('build_identity')
    if isinstance(raw, Mapping):
        return BuildIdentity.from_mapping(raw)
    package = manifest.get('package')
    official = manifest.get('official')
    if isinstance(package, Mapping) and isinstance(official, Mapping):
        return BuildIdentity.from_mapping({'package': package.get('name'), 'version_code': package.get('version_code'), 'resource_version': package.get('resource_version'), 'abi': package.get('abi'), 'libg_sha256': official.get('libg_sha256'), 'resource_sha256': official.get('resource_sha256'), 'ruleset_id': manifest.get('ruleset_id')})
    return None

def admit_manifest(manifest: Mapping[str, Any], *, expected_identity: BuildIdentity) -> AdmissionDecision:
    reasons: list[str] = []
    provenance = manifest.get('provenance') if isinstance(manifest.get('provenance'), Mapping) else {}
    training_value = manifest.get('training_admissible', provenance.get('training_admissible'))
    if training_value is not True:
        validation = manifest.get('validation')
        if not isinstance(validation, Mapping) or validation.get('training_admissible') is not True:
            reasons.append('training_admissible_false')
    parity = manifest.get('parity_status', provenance.get('parity_status'))
    if parity is None and isinstance(manifest.get('validation'), Mapping):
        parity = manifest['validation'].get('parity_status')
    if parity not in OFFICIAL_PARITY_STATUSES:
        reasons.append('parity_status_not_official')
    identity = _identity_from_manifest(manifest)
    if identity is None:
        reasons.append('build_identity_missing')
    else:
        reasons.extend(identity.validation_errors(expected=expected_identity))
    validation = manifest.get('validation')
    if isinstance(validation, Mapping) and validation.get('official_identity_matches_expected') is False:
        reasons.append('official_identity_validation_failed')
    if isinstance(validation, Mapping) and validation.get('loaded_library_matches_official') is False:
        reasons.append('loaded_library_mismatch')
    return AdmissionDecision(not reasons, tuple(dict.fromkeys(reasons)))

def admit_transition(row: Mapping[str, Any], *, expected_identity: BuildIdentity) -> AdmissionDecision:
    reasons: list[str] = []
    provenance = row.get('provenance') if isinstance(row.get('provenance'), Mapping) else {}
    if row.get('training_admissible', provenance.get('training_admissible')) is not True:
        reasons.append('training_admissible_false')
    if row.get('parity_status', provenance.get('parity_status')) not in OFFICIAL_PARITY_STATUSES:
        reasons.append('parity_status_not_official')
    identity = _identity_from_manifest(row)
    if identity is None:
        reasons.append('build_identity_missing')
    else:
        reasons.extend(identity.validation_errors(expected=expected_identity))
    return AdmissionDecision(not reasons, tuple(dict.fromkeys(reasons)))

def admit_trace_header(header: Mapping[str, Any], *, expected_identity: BuildIdentity) -> AdmissionDecision:
    if not isinstance(header, Mapping):
        return AdmissionDecision(False, ('trace_header_not_object',))
    reasons: list[str] = []
    if header.get('type') != 'header':
        reasons.append('trace_header_type_invalid')
    if header.get('schema') != 1:
        reasons.append('trace_schema_unsupported')
    if header.get('protocol') != 'cr-android-headless.v1':
        reasons.append('trace_protocol_mismatch')
    build = header.get('build')
    if not isinstance(build, Mapping):
        reasons.append('trace_build_missing')
        return AdmissionDecision(False, tuple(dict.fromkeys(reasons)))
    payload = {'training_admissible': header.get('training_admissible'), 'parity_status': header.get('parity_status'), 'build_identity': build.get('build_identity')}
    decision = admit_manifest(payload, expected_identity=expected_identity)
    reasons.extend(decision.reasons)
    if header.get('identity_status') == 'mismatch':
        reasons.append('trace_identity_status_mismatch')
    captured_errors = header.get('identity_errors')
    if captured_errors not in (None, []) and (not isinstance(captured_errors, list)):
        reasons.append('trace_identity_errors_invalid')
    elif isinstance(captured_errors, list) and captured_errors:
        reasons.append('trace_identity_errors_present')
    return AdmissionDecision(not reasons, tuple(dict.fromkeys(reasons)))

def load_and_admit(path: str | Path, *, expected_identity: BuildIdentity) -> AdmissionDecision:
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, Mapping):
        return AdmissionDecision(False, ('manifest_not_object',))
    return admit_manifest(value, expected_identity=expected_identity)
__all__ = ['AdmissionDecision', 'OFFICIAL_PARITY_STATUSES', 'PROVENANCE_SCHEMA', 'admit_manifest', 'admit_trace_header', 'admit_transition', 'load_and_admit', 'provenance_envelope']
