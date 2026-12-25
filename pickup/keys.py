"""Provider API key-ring: multi-key pools, quota-exhaustion tracking, and rotation.

Environment variables (extensible per provider via ``PROVIDER_KEY_SPECS``):
  - ``GEMINI_API_KEYS`` (comma/newline/semicolon-separated list) + ``GEMINI_API_KEY`` fallback
  - ``GROQ_API_KEYS`` / ``GROQ_API_KEY``
  - ``NVIDIA_API_KEYS`` / ``NVIDIA_API_KEY``
  - ``OPENAI_API_KEYS`` / ``OPENAI_API_KEY``

Per-key exhaustion state is persisted to ``~/.config/pickup/key_state.json``
(configurable via ``PICKUP_KEY_STATE_FILE`` or ``KeyRing(state_path=...)``)
keyed by a SHA-256 fingerprint — raw API keys are never written to disk or logs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DEFAULT_KEY_STATE_PATH = Path.home() / ".config" / "pickup" / "key_state.json"
PACIFIC_TZ = ZoneInfo("America/Los_Angeles")


@dataclass(frozen=True)
class ProviderKeySpec:
    id: str
    label: str
    list_env: str
    single_env: str = ""


PROVIDER_KEY_SPECS: dict[str, ProviderKeySpec] = {
    "gemini": ProviderKeySpec(
        id="gemini",
        label="Google Gemini",
        list_env="GEMINI_API_KEYS",
        single_env="GEMINI_API_KEY",
    ),
    "groq": ProviderKeySpec(
        id="groq",
        label="Groq",
        list_env="GROQ_API_KEYS",
        single_env="GROQ_API_KEY",
    ),
    "nvidia": ProviderKeySpec(
        id="nvidia",
        label="NVIDIA NIM",
        list_env="NVIDIA_API_KEYS",
        single_env="NVIDIA_API_KEY",
    ),
    "openai": ProviderKeySpec(
        id="openai",
        label="OpenAI-Compatible",
        list_env="OPENAI_API_KEYS",
        single_env="OPENAI_API_KEY",
    ),
}

KEYS_ENV: dict[str, tuple[str, str]] = {
    pid: (spec.list_env, spec.single_env)
    for pid, spec in PROVIDER_KEY_SPECS.items()
}

_RETRY_DURATION_RE = re.compile(
    r"retry\s+(?:in|after)\s+((?:\d+(?:\.\d+)?\s*[dhms]\s*)+)",
    re.IGNORECASE,
)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms])", re.IGNORECASE)
_RETRY_SECONDS_RE = re.compile(
    r"(?:retry[-_ ]?after|retrydelay)[\"'=: ]+(\d+(?:\.\d+)?)\s*s?",
    re.IGNORECASE,
)
_PER_MINUTE_RE = re.compile(
    r"\b(?:per[- ]minute|rpm|tpm|requests per minute|tokens per minute)\b",
    re.IGNORECASE,
)
_QUOTA_TOKENS = (
    "429",
    "resource_exhausted",
    "rate_limit_exceeded",
    "rate limit",
    "quota",
    "too many requests",
    "rpd",
    "rpm",
)
_AUTH_STATUS_RE = re.compile(r"\b(?:401|403)\b")
_AUTH_KEY_TOKENS = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "api key expired",
    "api_key_expired",
    "api key has expired",
    "api key revoked",
    "key is invalid",
    "key has expired",
    "unauthenticated",
    "permission_denied",
    "permission denied",
    "unauthorized",
    "authentication failed",
    "invalid authentication",
    "invalid x-api-key",
    "invalid x-goog-api-key",
)
_KEY_CONTEXT_TOKENS = ("api key", "api_key", "apikey", "auth", "token", "credential")


def mask_key(key: str) -> str:
    """Return a safe display mask for an API key (never reveals the full secret)."""
    k = (key or "").strip()
    if len(k) >= 12:
        return f"{k[:6]}…{k[-4:]}"
    if len(k) >= 6:
        return f"{k[:3]}…{k[-2:]}"
    return "***" if k else ""


def key_fingerprint(key: str) -> str:
    """Stable non-reversible identifier for persisting per-key quota state."""
    return hashlib.sha256((key or "").strip().encode("utf-8")).hexdigest()[:16]


def parse_key_list(raw: str) -> list[str]:
    """Split a comma, newline, or semicolon separated key list and dedupe in order."""
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[,;\r\n]+", raw):
        k = part.strip().strip('"').strip("'")
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def is_quota_error(error: Any, status_code: int | None = None) -> bool:
    """Return True if an exception, status code, or error string indicates quota/rate-limit exhaustion."""
    if status_code == 429:
        return True
    for attr in ("status", "status_code", "code"):
        val = getattr(error, attr, None)
        if val in (429, 8, "429", "RESOURCE_EXHAUSTED", "rate_limit_exceeded"):
            return True
    text = str(error or "").lower()
    return any(tok in text for tok in _QUOTA_TOKENS)


def is_auth_key_error(error: Any, status_code: int | None = None) -> bool:
    """Return True if an exception, status code, or error string indicates an invalid/unauthorized API key."""
    if status_code in (401, 403):
        return True
    for attr in ("status", "status_code", "code"):
        val = getattr(error, attr, None)
        if val in (
            401,
            403,
            7,   # gRPC PERMISSION_DENIED
            16,  # gRPC UNAUTHENTICATED
            "401",
            "403",
            "UNAUTHENTICATED",
            "PERMISSION_DENIED",
            "API_KEY_INVALID",
            "invalid_api_key",
        ):
            return True
    text = str(error or "").lower()
    if not text:
        return False
    if any(tok in text for tok in _AUTH_KEY_TOKENS):
        return True
    if _AUTH_STATUS_RE.search(text):
        return True
    if "invalid_argument" in text and any(ctx in text for ctx in _KEY_CONTEXT_TOKENS):
        return True
    return False


def classify_key_error(error: Any, status_code: int | None = None) -> str | None:
    """Classify a provider error into ``"quota"``, ``"auth"``, or ``None``."""
    if status_code in (401, 403):
        return "auth"
    if status_code == 429:
        return "quota"
    if is_quota_error(error, status_code=status_code):
        return "quota"
    if is_auth_key_error(error, status_code=status_code):
        return "auth"
    return None


def provider_for_env(env_name: str, *, specs: dict[str, ProviderKeySpec] | None = None) -> str:
    """Map an API key env var name (e.g. ``GROQ_API_KEY``) to its KeyRing provider id."""
    name = (env_name or "").strip()
    if not name:
        return ""
    table = specs if specs is not None else PROVIDER_KEY_SPECS
    for pid, spec in table.items():
        if name in (spec.list_env, spec.single_env):
            return pid
    derived = name
    for suffix in ("_API_KEYS", "_API_KEY", "_KEYS", "_KEY"):
        if derived.endswith(suffix) and len(derived) > len(suffix):
            derived = derived[: -len(suffix)]
            break
    return derived.lower()


def list_env_for(env_name: str) -> str:
    """Return the plural ``*_KEYS`` env var name corresponding to a single-key env var."""
    name = (env_name or "").strip()
    if not name:
        return ""
    if name.endswith("_KEYS"):
        return name
    if name.endswith("_KEY"):
        return f"{name}S"
    return f"{name}_KEYS"


def next_pacific_midnight_ts(now: float | None = None) -> float:
    """Return the Unix timestamp for the next 00:00 America/Los_Angeles (Google RPD reset)."""
    now_ts = time.time() if now is None else float(now)
    dt_now = datetime.fromtimestamp(now_ts, tz=PACIFIC_TZ)
    next_day = dt_now.date() + timedelta(days=1)
    midnight = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0, tzinfo=PACIFIC_TZ)
    return midnight.timestamp()


def compute_exhausted_until(error_text: str = "", *, now: float | None = None) -> float:
    """Determine when an exhausted key should reopen (Unix timestamp).

    Priority:
      1. Explicit retry hint like ``retry in 15h8m16s`` or ``retry after 45m`` -> ``now + delta``
      2. Explicit numeric ``retry-after: 120`` / ``retryDelay: 60s`` -> ``now + seconds``
      3. Per-minute limit wording (``per-minute`` / ``RPM`` / ``TPM``) -> ``now + 60s``
      4. Default (RPD exhaustion) -> next midnight Pacific (``America/Los_Angeles``)
    """
    now_ts = time.time() if now is None else float(now)
    msg = str(error_text or "")

    m = _RETRY_DURATION_RE.search(msg)
    if m:
        total_s = 0.0
        for num_s, unit in _DURATION_PART_RE.findall(m.group(1)):
            val = float(num_s)
            u = unit.lower()
            if u == "d":
                total_s += val * 86400.0
            elif u == "h":
                total_s += val * 3600.0
            elif u == "m":
                total_s += val * 60.0
            elif u == "s":
                total_s += val
        if total_s > 0:
            return now_ts + total_s

    m2 = _RETRY_SECONDS_RE.search(msg)
    if m2:
        secs = float(m2.group(1))
        if secs > 0:
            return now_ts + secs

    if _PER_MINUTE_RE.search(msg):
        return now_ts + 60.0

    return next_pacific_midnight_ts(now_ts)


def format_reopens_in(seconds: float) -> str:
    """Format remaining cooldown as ``<M>m`` (< 60 min) or ``<H>h <M>m`` / ``<H>h``."""
    if seconds <= 0:
        return "now"
    total_mins = max(1, int(math.ceil(seconds / 60.0)))
    if total_mins < 60:
        return f"{total_mins}m"
    hours, mins = divmod(total_mins, 60)
    return f"{hours}h {mins}m" if mins else f"{hours}h"


def resolve_key_state_path(state_path: str | Path | None = None) -> Path:
    if state_path:
        return Path(state_path).expanduser()
    env_override = os.environ.get("PICKUP_KEY_STATE_FILE", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return DEFAULT_KEY_STATE_PATH


class KeyRing:
    """Manages provider API key pools and persists per-key quota exhaustion state."""

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        specs: dict[str, ProviderKeySpec] | None = None,
        env: dict[str, str] | None = None,
    ):
        self.state_path = resolve_key_state_path(state_path)
        self.specs = dict(specs or PROVIDER_KEY_SPECS)
        self._env = env

    def _getenv(self, name: str) -> str:
        if not name:
            return ""
        if self._env is not None:
            return self._env.get(name, "")
        return os.environ.get(name, "")

    def _load_state(self) -> dict[str, Any]:
        try:
            raw = self.state_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("keys"), dict):
                return data
        except (OSError, ValueError):
            pass
        return {"version": 1, "keys": {}}

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.parent / f".{self.state_path.name}.{os.getpid()}.tmp"
        payload = json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(payload)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self.state_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def keys_for(self, provider: str, *, extra_env: str = "") -> list[str]:
        """Return deduplicated configured keys for ``provider`` in priority order."""
        spec = self.specs.get(provider)
        keys: list[str] = []
        seen: set[str] = set()

        def _add_many(items: list[str]) -> None:
            for item in items:
                if item and item not in seen:
                    seen.add(item)
                    keys.append(item)

        if spec is not None:
            _add_many(parse_key_list(self._getenv(spec.list_env)))
            _add_many(parse_key_list(self._getenv(spec.single_env)))
        if extra_env:
            extra_list = list_env_for(extra_env)
            known = (spec.list_env, spec.single_env) if spec is not None else ()
            if extra_list and extra_list not in known:
                _add_many(parse_key_list(self._getenv(extra_list)))
            if extra_env not in known:
                _add_many(parse_key_list(self._getenv(extra_env)))
        return keys

    def has_pool(self, provider: str, *, extra_env: str = "") -> bool:
        """Return True if a ``*_KEYS`` list env is set or more than one key is configured."""
        spec = self.specs.get(provider)
        if spec is not None and self._getenv(spec.list_env).strip():
            return True
        if extra_env:
            extra_list = list_env_for(extra_env)
            if extra_list and self._getenv(extra_list).strip():
                return True
        return len(self.keys_for(provider, extra_env=extra_env)) > 1

    def _state_id(self, provider: str, key: str) -> str:
        return f"{provider}:{key_fingerprint(key)}"

    def is_invalid(self, provider: str, key: str) -> tuple[bool, str, float | None]:
        state = self._load_state()
        entry = state.get("keys", {}).get(self._state_id(provider, key))
        if not isinstance(entry, dict):
            return False, "", None
        if entry.get("invalid") is True:
            marked = entry.get("marked_at", entry.get("updated_at"))
            try:
                marked_f = float(marked) if marked is not None else None
            except (TypeError, ValueError):
                marked_f = None
            return True, str(entry.get("reason") or ""), marked_f
        return False, "", None

    def mark_invalid(
        self,
        provider: str,
        key: str,
        reason: str = "",
        *,
        now: float | None = None,
    ) -> None:
        now_ts = time.time() if now is None else float(now)
        state = self._load_state()
        state.setdefault("keys", {})[self._state_id(provider, key)] = {
            "provider": provider,
            "masked": mask_key(key),
            "invalid": True,
            "reason": str(reason or "invalid key")[:240],
            "marked_at": round(now_ts, 3),
            "updated_at": round(now_ts, 3),
        }
        self._save_state(state)

    def is_exhausted(self, provider: str, key: str, *, now: float | None = None) -> tuple[bool, float | None, str]:
        now_ts = time.time() if now is None else float(now)
        state = self._load_state()
        entry = state.get("keys", {}).get(self._state_id(provider, key))
        if not isinstance(entry, dict):
            return False, None, ""
        if entry.get("invalid") is True:
            return False, None, ""
        until = entry.get("exhausted_until")
        if until is None:
            return False, None, ""
        try:
            until_f = float(until)
        except (TypeError, ValueError):
            return False, None, ""
        if until_f <= now_ts:
            return False, None, ""
        return True, until_f, str(entry.get("reason") or "")

    def mark_exhausted(
        self,
        provider: str,
        key: str,
        reason: str = "",
        *,
        now: float | None = None,
        exhausted_until: float | None = None,
    ) -> float:
        now_ts = time.time() if now is None else float(now)
        until = float(exhausted_until) if exhausted_until is not None else compute_exhausted_until(reason, now=now_ts)
        state = self._load_state()
        state.setdefault("keys", {})[self._state_id(provider, key)] = {
            "provider": provider,
            "masked": mask_key(key),
            "invalid": False,
            "exhausted_until": round(until, 3),
            "reason": str(reason or "quota exhausted")[:240],
            "updated_at": round(now_ts, 3),
        }
        self._save_state(state)
        return until

    def clear_key(self, provider: str, key: str) -> None:
        state = self._load_state()
        keys_map = state.get("keys", {})
        sid = self._state_id(provider, key)
        if sid in keys_map:
            keys_map.pop(sid, None)
            self._save_state(state)

    def reset_key(self, target: str, *, provider: str | None = None) -> int:
        """Clear persisted invalid/exhausted state matching ``target`` (``all``, masked key, fingerprint, or raw key)."""
        tok = (target or "").strip()
        if not tok:
            return 0
        state = self._load_state()
        keys_map = state.get("keys", {})
        if not keys_map:
            return 0
        tok_fp = key_fingerprint(tok)
        to_remove: list[str] = []
        for sid, entry in keys_map.items():
            if not isinstance(entry, dict):
                continue
            entry_prov = str(entry.get("provider") or sid.split(":", 1)[0])
            if provider and entry_prov != provider:
                continue
            fp = sid.split(":", 1)[1] if ":" in sid else sid
            masked = str(entry.get("masked") or "")
            if tok.lower() == "all":
                to_remove.append(sid)
            elif tok in (sid, fp, masked) or tok_fp == fp or (len(tok) >= 4 and (fp.startswith(tok) or tok in masked)):
                to_remove.append(sid)
        for sid in to_remove:
            keys_map.pop(sid, None)
        if to_remove:
            self._save_state(state)
        return len(to_remove)

    def healthy_keys(self, provider: str, *, now: float | None = None, extra_env: str = "") -> list[str]:
        now_ts = time.time() if now is None else float(now)
        out: list[str] = []
        for k in self.keys_for(provider, extra_env=extra_env):
            invalid, _, _ = self.is_invalid(provider, k)
            if invalid:
                continue
            exhausted, _, _ = self.is_exhausted(provider, k, now=now_ts)
            if not exhausted:
                out.append(k)
        return out

    def next_key(
        self,
        provider: str,
        *,
        exclude: set[str] | None = None,
        now: float | None = None,
        extra_env: str = "",
    ) -> str | None:
        skip = exclude or set()
        for k in self.healthy_keys(provider, now=now, extra_env=extra_env):
            if k not in skip:
                return k
        return None

    def earliest_reopen(
        self,
        provider: str,
        *,
        now: float | None = None,
        extra_env: str = "",
    ) -> tuple[float | None, str]:
        now_ts = time.time() if now is None else float(now)
        earliest: float | None = None
        for k in self.keys_for(provider, extra_env=extra_env):
            exhausted, until, _ = self.is_exhausted(provider, k, now=now_ts)
            if exhausted and until is not None:
                if earliest is None or until < earliest:
                    earliest = until
        if earliest is None:
            return None, ""
        return earliest, format_reopens_in(earliest - now_ts)

    def availability(
        self,
        provider: str,
        *,
        now: float | None = None,
        extra_env: str = "",
    ) -> tuple[bool, str]:
        """Return (available, reason) for a provider's key pool."""
        spec = self.specs.get(provider)
        env_hint = (spec.single_env or spec.list_env) if spec else (extra_env or f"{provider.upper()}_API_KEY")
        all_keys = self.keys_for(provider, extra_env=extra_env)
        if not all_keys:
            return False, f"needs {env_hint}"
        healthy = self.healthy_keys(provider, now=now, extra_env=extra_env)
        if healthy:
            return True, "ready"
        _, reopens_in = self.earliest_reopen(provider, now=now, extra_env=extra_env)
        if reopens_in:
            return False, f"all keys exhausted · reopens in {reopens_in}"
        invalid_count = sum(1 for k in all_keys if self.is_invalid(provider, k)[0])
        if invalid_count == len(all_keys):
            return False, "all keys invalid"
        return False, "all keys exhausted"

    def status(
        self,
        provider: str | None = None,
        *,
        now: float | None = None,
        include_empty: bool = False,
    ) -> dict[str, Any]:
        """Return JSON-serializable key pool status grouped by provider (keys are always masked)."""
        now_ts = time.time() if now is None else float(now)
        target_ids = [provider] if provider else list(self.specs.keys())
        providers_out: list[dict[str, Any]] = []

        for pid in target_ids:
            spec = self.specs.get(pid)
            if spec is None:
                continue
            raw_keys = self.keys_for(pid)
            # Always include Gemini (primary provider) even if empty; other providers only when configured
            if not raw_keys and not include_empty and pid != "gemini" and provider != pid:
                continue
            key_rows: list[dict[str, Any]] = []
            first_healthy_marked = False
            healthy_count = 0
            exhausted_count = 0
            invalid_count = 0

            for k in raw_keys:
                invalid, inv_reason, marked_at = self.is_invalid(pid, k)
                if invalid:
                    invalid_count += 1
                    key_rows.append({
                        "masked": mask_key(k),
                        "fingerprint": key_fingerprint(k),
                        "status": "invalid",
                        "invalid": True,
                        "active": False,
                        "exhausted_until": None,
                        "reopens_in": "",
                        "reason": inv_reason,
                        "marked_at": marked_at,
                    })
                    continue
                exhausted, until, reason = self.is_exhausted(pid, k, now=now_ts)
                if exhausted and until is not None:
                    exhausted_count += 1
                    key_rows.append({
                        "masked": mask_key(k),
                        "fingerprint": key_fingerprint(k),
                        "status": "exhausted",
                        "invalid": False,
                        "active": False,
                        "exhausted_until": until,
                        "reopens_in": format_reopens_in(until - now_ts),
                        "reason": reason,
                    })
                else:
                    healthy_count += 1
                    is_active = not first_healthy_marked
                    first_healthy_marked = True
                    key_rows.append({
                        "masked": mask_key(k),
                        "fingerprint": key_fingerprint(k),
                        "status": "ok",
                        "invalid": False,
                        "active": is_active,
                        "exhausted_until": None,
                        "reopens_in": "",
                        "reason": "",
                    })

            providers_out.append({
                "id": spec.id,
                "label": spec.label,
                "list_env": spec.list_env,
                "single_env": spec.single_env,
                "total": len(raw_keys),
                "healthy": healthy_count,
                "exhausted": exhausted_count,
                "invalid": invalid_count,
                "keys": key_rows,
            })

        return {
            "state_file": str(self.state_path),
            "providers": providers_out,
        }


def key_status_json(
    provider: str | None = None,
    *,
    state_path: str | Path | None = None,
    now: float | None = None,
) -> str:
    """Return formatted JSON string of key pool status (used by CLI and Pickup.app)."""
    ring = KeyRing(state_path=state_path)
    return json.dumps(ring.status(provider=provider, now=now), indent=2)
