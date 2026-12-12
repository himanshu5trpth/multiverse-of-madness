"""Security & safety policy: read-only default, digest-bound ActionIntent, path containment."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class PolicyMode(str, Enum):
    READ_ONLY = "read_only"
    ALLOW_WRITE = "allow_write"


class PolicyViolationError(PermissionError):
    """Raised when an operation violates read-only policy, intent digest, or path containment."""


def compute_payload_digest(payload: Any) -> str:
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ActionIntent:
    action_type: str
    target_path: str
    payload_digest: str
    approved: bool = False
    reason: str = ""

    @classmethod
    def create(
        cls,
        action_type: str,
        target_path: str | Path,
        payload: Any,
        approved: bool = False,
        reason: str = "",
    ) -> ActionIntent:
        return cls(
            action_type=action_type,
            target_path=str(target_path),
            payload_digest=compute_payload_digest(payload),
            approved=approved,
            reason=reason,
        )


def contain_path(base_dir: str | Path, target_path: str | Path) -> Path:
    """Resolve target_path safely within base_dir, blocking traversal and symlink escapes."""
    base = Path(base_dir).resolve()
    raw_target = Path(target_path)
    resolved = raw_target.resolve() if raw_target.is_absolute() else (base / raw_target).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise PolicyViolationError(
            f"Path containment violation: '{resolved}' escapes base directory '{base}'."
        ) from exc
    return resolved


def authorize_write(
    mode: PolicyMode,
    intent: ActionIntent,
    payload: Any,
    base_dir: str | Path | None = None,
    dry_run: bool = False,
) -> Path | None:
    """Validate policy mode, ActionIntent approval + digest, and path containment."""
    if dry_run:
        return None
    if mode != PolicyMode.ALLOW_WRITE:
        raise PolicyViolationError(
            f"Write blocked: policy is {mode.value}. Pass --output/--install-host explicitly to authorize."
        )
    if not intent.approved:
        raise PolicyViolationError(
            f"Write blocked: ActionIntent for '{intent.action_type}' is not approved."
        )
    actual_digest = compute_payload_digest(payload)
    if actual_digest != intent.payload_digest:
        raise PolicyViolationError(
            f"Write blocked: ActionIntent digest mismatch ({actual_digest[:12]} != {intent.payload_digest[:12]})."
        )
    if base_dir is not None:
        return contain_path(base_dir, intent.target_path)
    return Path(intent.target_path).resolve()
