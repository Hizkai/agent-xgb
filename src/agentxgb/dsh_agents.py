"""Stdlib-only client for the agent-xgb DeepSeek Harness presets.

The client invokes ``dsh --profile agentxgb --json`` once per request, selects
the role preset through ``AGENTXGB_PRESET``, validates the returned strict JSON
against the role contract, and records a local audit log under
``.cache/dsh_logs/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_DSH_BIN = (
    "/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh"
)
DEFAULT_PROFILE = "agentxgb"
DEFAULT_API_KEY = "magpie"

ROLES = {
    "proposer": "agentxgb-proposer",
    "namer": "agentxgb-namer",
    "reviewer": "agentxgb-reviewer",
}
PRESET_TO_ROLE = {preset: role for role, preset in ROLES.items()}

SCHEMA_VERSIONS = {
    "proposer": "agentxgb.proposer.v1",
    "namer": "agentxgb.namer.v1",
    "reviewer": "agentxgb.reviewer.v1",
}

PROPOSAL_OPS = {"add", "refine", "split", "derive", "merge", "retire"}
MATCHER_COMBINES = {"any", "all"}
REVIEW_VERDICTS = {"match", "not_match", "ambiguous"}


class DshError(RuntimeError):
    """Base class for all DSH client errors."""

    def __init__(self, message: str, *, log_path: Path | str | None = None) -> None:
        self.message = message
        self.log_path = Path(log_path) if log_path is not None else None
        super().__init__(self._render())

    def _render(self) -> str:
        if self.log_path is None:
            return self.message
        return f"{self.message} [log: {self.log_path}]"

    def attach_log_path(self, log_path: Path | str | None) -> None:
        if self.log_path is None and log_path is not None:
            self.log_path = Path(log_path)
            self.args = (self._render(),)


class DshConfigurationError(DshError):
    """Raised when the profile, preset, binary, or input is misconfigured."""


class DshTimeoutError(DshError):
    """Raised when a DSH invocation exceeds its timeout."""


class DshProcessError(DshError):
    """Raised when DSH exits non-zero."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stdout: str = "",
        stderr: str = "",
        log_path: Path | str | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(message, log_path=log_path)


class DshProtocolError(DshError):
    """Raised when the headless JSON event stream is malformed."""


class DshRunError(DshError):
    """Raised when a DSH turn finishes without a completed reason."""

    def __init__(
        self,
        message: str,
        *,
        reason: Mapping[str, Any] | None = None,
        log_path: Path | str | None = None,
    ) -> None:
        self.reason = dict(reason) if reason is not None else None
        super().__init__(message, log_path=log_path)


class DshInvalidJSONError(DshProtocolError):
    """Raised when the final assistant text is not strict JSON."""


class DshSchemaError(DshProtocolError):
    """Raised when a role response violates its JSON contract."""


@dataclass(frozen=True)
class AgentRun:
    """One completed DSH invocation."""

    data: dict[str, Any] | None
    raw_text: str
    session_id: str | None
    preset: str
    log_path: Path | None
    duration_s: float
    stderr: str
    events: tuple[dict[str, Any], ...] = ()


def resolve_preset(role_or_preset: str) -> str:
    """Resolve a short role name or a full preset id."""
    value = role_or_preset.strip()
    if value in ROLES:
        return ROLES[value]
    if value in PRESET_TO_ROLE:
        return value
    supported = ", ".join([*ROLES, *PRESET_TO_ROLE])
    raise DshConfigurationError(
        f"unknown DSH role or preset {role_or_preset!r}; expected one of: {supported}"
    )


def build_prompt(role_or_preset: str, payload: Mapping[str, Any] | str) -> str:
    """Build the user prompt from a structured payload or a raw string."""
    preset = resolve_preset(role_or_preset)
    role = PRESET_TO_ROLE[preset]
    if isinstance(payload, str):
        if not payload.strip():
            raise DshConfigurationError("prompt payload must not be empty")
        return payload
    if not isinstance(payload, Mapping):
        raise TypeError(
            "payload must be a mapping (serialized as JSON) or a non-empty string"
        )
    try:
        encoded = json.dumps(
            dict(payload),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    except (TypeError, ValueError) as exc:
        raise DshConfigurationError(f"payload is not strict JSON: {exc}") from exc
    return (
        f"Process this agent-xgb input for role {role} ({preset}) according to "
        "your role contract.\n\n"
        f"INPUT JSON:\n{encoded}\n\n"
        "Return only the JSON object required by your role contract."
    )


def validate_role_result(
    role: str,
    data: Mapping[str, Any],
    payload: Mapping[str, Any] | None = None,
) -> None:
    """Validate one parsed role response against its public contract."""
    role_name = PRESET_TO_ROLE.get(resolve_preset(role), role)
    if not isinstance(data, Mapping):
        raise DshSchemaError(f"{role_name} response must be a JSON object")
    payload_dict = dict(payload) if isinstance(payload, Mapping) else None
    if role_name == "proposer":
        _validate_proposer(data)
    elif role_name == "namer":
        _validate_namer(data)
    elif role_name == "reviewer":
        _validate_reviewer(data, payload_dict)
    else:
        raise DshConfigurationError(f"no validator for role {role_name!r}")


def run_preset(
    preset: str,
    prompt: str,
    *,
    timeout_s: float = 300,
    dsh_bin: str | None = None,
    profile: str | None = None,
    workdir: str | Path | None = None,
    log_dir: str | Path | None = None,
) -> AgentRun:
    """Run one raw prompt under a full preset id or short role name."""
    resolved_preset = resolve_preset(preset)
    if not isinstance(prompt, str) or not prompt.strip():
        raise DshConfigurationError("prompt must be a non-empty string")
    _validate_timeout(timeout_s)

    executable = _resolve_dsh_bin(dsh_bin)
    resolved_profile = _resolve_profile(profile)
    cwd = _resolve_workdir(workdir)
    resolved_log_dir = _resolve_log_dir(log_dir, cwd)

    command = [
        executable,
        "--profile",
        resolved_profile,
        "--json",
        "--permission-mode",
        "read-only",
        "--approval-policy",
        "never",
        "-",
    ]
    env = os.environ.copy()
    env["AGENTXGB_PRESET"] = resolved_preset
    env["AGENTXGB_API_KEY"] = DEFAULT_API_KEY

    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            input=prompt,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_s,
            cwd=str(cwd),
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        duration_s = round(time.monotonic() - started, 6)
        stdout = _coerce_text(exc.stdout)
        stderr = _coerce_text(exc.stderr)
        record = _base_log_record(
            preset=resolved_preset,
            profile=resolved_profile,
            command=command,
            cwd=cwd,
            prompt=prompt,
            timeout_s=timeout_s,
            duration_s=duration_s,
            returncode=None,
            stdout=stdout,
            stderr=stderr,
        )
        record["error"] = {
            "type": "timeout",
            "message": f"DSH timed out after {timeout_s} seconds",
        }
        log_path = _write_log(resolved_log_dir, resolved_preset, record)
        raise DshTimeoutError(
            f"DSH timed out after {timeout_s} seconds",
            log_path=log_path,
        ) from exc
    except OSError as exc:
        duration_s = round(time.monotonic() - started, 6)
        record = _base_log_record(
            preset=resolved_preset,
            profile=resolved_profile,
            command=command,
            cwd=cwd,
            prompt=prompt,
            timeout_s=timeout_s,
            duration_s=duration_s,
            returncode=None,
            stdout="",
            stderr=str(exc),
        )
        record["error"] = {"type": "os_error", "message": str(exc)}
        log_path = _write_log(resolved_log_dir, resolved_preset, record)
        raise DshConfigurationError(
            f"failed to launch DSH at {executable!r}: {exc}",
            log_path=log_path,
        ) from exc

    duration_s = round(time.monotonic() - started, 6)
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    record = _base_log_record(
        preset=resolved_preset,
        profile=resolved_profile,
        command=command,
        cwd=cwd,
        prompt=prompt,
        timeout_s=timeout_s,
        duration_s=duration_s,
        returncode=completed.returncode,
        stdout=stdout,
        stderr=stderr,
    )

    events, stream_error, session_id = _scan_stream(stdout)
    record["session_id"] = session_id

    if completed.returncode != 0:
        detail = _first_nonempty_line(stderr) or _first_nonempty_line(stdout)
        message = f"DSH exited with code {completed.returncode}"
        if detail:
            message = f"{message}: {detail}"
        record["error"] = {"type": "process_error", "message": message}
        log_path = _write_log(resolved_log_dir, resolved_preset, record)
        raise DshProcessError(
            message,
            returncode=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            log_path=log_path,
        )

    if stream_error is not None:
        record["error"] = {"type": "protocol_error", "message": stream_error}
        log_path = _write_log(resolved_log_dir, resolved_preset, record)
        raise DshProtocolError(stream_error, log_path=log_path)

    try:
        _, text, reason, final_session_id = _extract_final(events)
    except DshError as exc:
        record["error"] = {
            "type": type(exc).__name__,
            "message": exc.message,
        }
        log_path = _write_log(resolved_log_dir, resolved_preset, record)
        exc.attach_log_path(log_path)
        raise
    if session_id is not None and final_session_id is not None:
        if session_id != final_session_id:
            message = (
                f"DSH session event id {session_id!r} does not match final event id "
                f"{final_session_id!r}"
            )
            record["error"] = {"type": "protocol_error", "message": message}
            log_path = _write_log(resolved_log_dir, resolved_preset, record)
            raise DshProtocolError(message, log_path=log_path)
    session_id = final_session_id or session_id
    record["session_id"] = session_id

    if reason is None or reason.get("kind") != "completed":
        kind = reason.get("kind") if isinstance(reason, Mapping) else None
        message = f"DSH turn did not complete (reason: {kind or 'missing'})"
        record["error"] = {
            "type": "run_error",
            "message": message,
            "reason": dict(reason) if isinstance(reason, Mapping) else None,
        }
        log_path = _write_log(resolved_log_dir, resolved_preset, record)
        raise DshRunError(message, reason=reason, log_path=log_path)

    log_path = _write_log(resolved_log_dir, resolved_preset, record)
    return AgentRun(
        data=None,
        raw_text=text,
        session_id=session_id,
        preset=resolved_preset,
        log_path=log_path,
        duration_s=duration_s,
        stderr=stderr,
        events=tuple(events),
    )


def run_raw(
    role_or_preset: str,
    prompt: str,
    *,
    timeout_s: float = 300,
    dsh_bin: str | None = None,
    profile: str | None = None,
    workdir: str | Path | None = None,
    log_dir: str | Path | None = None,
) -> str:
    """Run a raw prompt and return the final assistant text without JSON parsing."""
    return run_preset(
        role_or_preset,
        prompt,
        timeout_s=timeout_s,
        dsh_bin=dsh_bin,
        profile=profile,
        workdir=workdir,
        log_dir=log_dir,
    ).raw_text


def run_agent_detailed(
    role: str,
    payload: Mapping[str, Any] | str,
    *,
    timeout_s: float = 300,
    dsh_bin: str | None = None,
    profile: str | None = None,
    workdir: str | Path | None = None,
    log_dir: str | Path | None = None,
    validate: bool = True,
) -> AgentRun:
    """Run a role and return the parsed result plus session and log metadata."""
    preset = resolve_preset(role)
    role_name = PRESET_TO_ROLE[preset]
    prompt = build_prompt(preset, payload)
    run = run_preset(
        preset,
        prompt,
        timeout_s=timeout_s,
        dsh_bin=dsh_bin,
        profile=profile,
        workdir=workdir,
        log_dir=log_dir,
    )
    try:
        data = parse_strict_json_object(run.raw_text, log_path=run.log_path)
        if validate:
            validate_role_result(
                role_name,
                data,
                payload if isinstance(payload, Mapping) else None,
            )
    except DshError as exc:
        exc.attach_log_path(run.log_path)
        _append_log_error(run.log_path, exc)
        raise

    _append_log_data(run.log_path, data)
    return replace(run, data=data)


def run_agent(
    role: str,
    payload: Mapping[str, Any] | str,
    *,
    timeout_s: float = 300,
    dsh_bin: str | None = None,
    profile: str | None = None,
    workdir: str | Path | None = None,
    log_dir: str | Path | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Run one role and return its validated strict JSON object."""
    return run_agent_detailed(
        role,
        payload,
        timeout_s=timeout_s,
        dsh_bin=dsh_bin,
        profile=profile,
        workdir=workdir,
        log_dir=log_dir,
        validate=validate,
    ).data or {}


def parse_strict_json_object(
    text: str,
    *,
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    """Parse strict JSON without accepting Markdown fences or NaN constants."""
    stripped = text.strip()
    if not stripped:
        raise DshInvalidJSONError(
            "DSH final response was empty; expected one strict JSON object",
            log_path=log_path,
        )
    try:
        parsed = json.loads(stripped, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise DshInvalidJSONError(
            f"DSH final response is not strict JSON: {exc}",
            log_path=log_path,
        ) from exc
    if not isinstance(parsed, dict):
        raise DshSchemaError(
            f"DSH final response must be a JSON object, got {type(parsed).__name__}",
            log_path=log_path,
        )
    return parsed


def _validate_timeout(timeout_s: float) -> None:
    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise DshConfigurationError("timeout_s must be a positive finite number")


def _resolve_dsh_bin(dsh_bin: str | None) -> str:
    raw = (
        dsh_bin
        or os.environ.get("AGENTXGB_DSH_BIN")
        or os.environ.get("DSH_BIN")
        or DEFAULT_DSH_BIN
    )
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(raw)
    if found is not None:
        return found
    if raw == DEFAULT_DSH_BIN:
        found = shutil.which("dsh")
        if found is not None:
            return found
    raise DshConfigurationError(f"DSH executable not found: {raw}")


def _resolve_profile(profile: str | None) -> str:
    value = (
        profile
        or os.environ.get("AGENTXGB_DSH_PROFILE")
        or DEFAULT_PROFILE
    ).strip()
    if not value:
        raise DshConfigurationError("DSH profile name must not be blank")
    return value


def _project_root() -> Path:
    module_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    env_workdir = os.environ.get("AGENTXGB_WORKDIR")
    if env_workdir:
        candidates.append(Path(env_workdir).expanduser())
    candidates.extend([module_root, Path.cwd()])
    for candidate in candidates:
        if (candidate / "dsh" / "agentxgb-bundle").is_dir():
            return candidate.resolve()
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file():
            return candidate.resolve()
    return module_root.resolve()


def _resolve_workdir(workdir: str | Path | None) -> Path:
    raw = workdir or os.environ.get("AGENTXGB_WORKDIR")
    path = Path(raw).expanduser() if raw else _project_root()
    resolved = path.resolve()
    if not resolved.is_dir():
        raise DshConfigurationError(f"DSH working directory does not exist: {resolved}")
    return resolved


def _resolve_log_dir(log_dir: str | Path | None, cwd: Path) -> Path:
    raw = log_dir or os.environ.get("AGENTXGB_DSH_LOG_DIR")
    if raw:
        return Path(raw).expanduser().resolve()
    return (cwd / ".cache" / "dsh_logs").resolve()


def _base_log_record(
    *,
    preset: str,
    profile: str,
    command: Sequence[str],
    cwd: Path,
    prompt: str,
    timeout_s: float,
    duration_s: float,
    returncode: int | None,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "created_at": _utc_now(),
        "role": PRESET_TO_ROLE.get(preset),
        "preset": preset,
        "profile": profile,
        "cwd": str(cwd),
        "command": list(command),
        "timeout_s": timeout_s,
        "duration_s": duration_s,
        "returncode": returncode,
        "session_id": None,
        "prompt_chars": len(prompt),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "stdout": stdout,
        "stderr": stderr,
    }
    if _should_log_prompt():
        record["prompt"] = prompt
    return record


def _should_log_prompt() -> bool:
    return os.environ.get("AGENTXGB_DSH_LOG_PROMPTS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _write_log(
    log_dir: Path,
    preset: str,
    record: Mapping[str, Any],
) -> Path | None:
    safe_preset = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in preset
    )
    filename = (
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
        f"-{safe_preset}-{uuid.uuid4().hex[:8]}.json"
    )
    path = log_dir / filename
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except OSError:
        return None
    return path


def _update_log(log_path: Path | None, update: Mapping[str, Any]) -> None:
    if log_path is None:
        return
    try:
        record = json.loads(log_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            return
        record.update(update)
        log_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, json.JSONDecodeError):
        return


def _append_log_error(log_path: Path | None, error: DshError) -> None:
    _update_log(
        log_path,
        {
            "error": {
                "type": type(error).__name__,
                "message": error.message,
            }
        },
    )


def _append_log_data(log_path: Path | None, data: Mapping[str, Any]) -> None:
    _update_log(log_path, {"data": dict(data), "validation": "ok"})


def _scan_stream(
    stdout: str,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    events: list[dict[str, Any]] = []
    session_id: str | None = None
    for line_number, line in enumerate(stdout.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return (
                events,
                f"DSH stdout line {line_number} is not strict JSON: {exc}",
                session_id,
            )
        if not isinstance(event, dict):
            return (
                events,
                f"DSH stdout line {line_number} must be a JSON object",
                session_id,
            )
        events.append(event)
        if event.get("type") == "session" and isinstance(event.get("sessionId"), str):
            session_id = event["sessionId"]
    return events, None, session_id


def _extract_final(
    events: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], str, Mapping[str, Any] | None, str | None]:
    if not events:
        raise DshProtocolError("DSH emitted no JSON events")
    final_events = [index for index, event in enumerate(events) if event.get("type") == "final"]
    if not final_events:
        error_event = next(
            (event for event in reversed(events) if event.get("type") == "error"),
            None,
        )
        if error_event is not None and isinstance(error_event.get("message"), str):
            raise DshProtocolError(
                f"DSH stream ended without a final event: {error_event['message']}"
            )
        raise DshProtocolError("DSH stream ended without a final event")
    if len(final_events) != 1 or final_events[0] != len(events) - 1:
        raise DshProtocolError("DSH stream must contain exactly one final event, at the end")

    final = events[-1]
    text = final.get("text")
    if not isinstance(text, str):
        raise DshProtocolError("DSH final event must carry string text")
    reason = final.get("reason")
    if reason is not None and not isinstance(reason, Mapping):
        raise DshProtocolError("DSH final event reason must be an object or null")
    final_session_id = final.get("sessionId")
    if final_session_id is not None and not isinstance(final_session_id, str):
        raise DshProtocolError("DSH final event sessionId must be a string")
    return final, text, reason, final_session_id


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r} is not allowed")


def _require_schema(data: Mapping[str, Any], expected: str) -> None:
    actual = data.get("schema_version")
    if actual != expected:
        raise DshSchemaError(
            f"schema_version must be {expected!r}, got {actual!r}"
        )


def _expect_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DshSchemaError(f"{where} must be an object")
    return value


def _expect_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise DshSchemaError(f"{where} must be an array")
    return value


def _expect_str(
    value: Any,
    where: str,
    *,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise DshSchemaError(f"{where} must be a string")
    if not allow_empty and not value.strip():
        raise DshSchemaError(f"{where} must be a non-empty string")
    return value


def _expect_number(
    value: Any,
    where: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise DshSchemaError(f"{where} must be a finite number")
    if minimum is not None and value < minimum:
        raise DshSchemaError(f"{where} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise DshSchemaError(f"{where} must be <= {maximum}")
    return float(value)


def _expect_str_list(value: Any, where: str) -> list[str]:
    items = _expect_list(value, where)
    return [_expect_str(item, f"{where}[{index}]") for index, item in enumerate(items)]


def _validate_matchers(value: Any, where: str, *, allow_empty: bool = False) -> None:
    matchers = _expect_list(value, where)
    if not allow_empty and not matchers:
        raise DshSchemaError(f"{where} must contain at least one matcher")
    for index, raw in enumerate(matchers):
        item_where = f"{where}[{index}]"
        matcher = _expect_mapping(raw, item_where)
        matcher_type = _expect_str(matcher.get("type"), f"{item_where}.type")
        if matcher_type not in {"host_dict", "host_regex", "path_regex"}:
            raise DshSchemaError(
                f"{item_where}.type must be host_dict, host_regex, or path_regex"
            )
        expr = matcher.get("expr")
        if isinstance(expr, str):
            _expect_str(expr, f"{item_where}.expr")
        elif isinstance(expr, list):
            _expect_str_list(expr, f"{item_where}.expr")
        else:
            raise DshSchemaError(f"{item_where}.expr must be a string or string array")
        _expect_number(matcher.get("matcher_v"), f"{item_where}.matcher_v")


def _validate_proposer(data: Mapping[str, Any]) -> None:
    _require_schema(data, SCHEMA_VERSIONS["proposer"])
    _expect_str(data.get("task_id"), "task_id", allow_empty=True)
    proposals = _expect_list(data.get("proposals"), "proposals")
    abstentions = _expect_list(data.get("abstentions"), "abstentions")
    if not proposals and not abstentions:
        raise DshSchemaError("proposer must return at least one proposal or abstention")

    seen_ids: set[str] = set()
    for index, raw in enumerate(proposals):
        where = f"proposals[{index}]"
        proposal = _expect_mapping(raw, where)
        local_id = _expect_str(proposal.get("local_id"), f"{where}.local_id")
        if local_id in seen_ids:
            raise DshSchemaError(f"{where}.local_id duplicates {local_id!r}")
        seen_ids.add(local_id)
        op = _expect_str(proposal.get("op"), f"{where}.op")
        if op not in PROPOSAL_OPS:
            raise DshSchemaError(
                f"{where}.op must be one of {sorted(PROPOSAL_OPS)}"
            )
        node = proposal.get("node")
        if node is not None:
            _expect_str(node, f"{where}.node")
        if op == "add" and node is not None:
            raise DshSchemaError(f"{where}.node must be null when op is 'add'")
        if op != "add" and node is None:
            raise DshSchemaError(f"{where}.node is required when op is {op!r}")

        for field in (
            "axis",
            "name",
            "definition",
            "why_not_xgb",
            "expected_mechanism",
        ):
            _expect_str(proposal.get(field), f"{where}.{field}")

        _validate_matchers(proposal.get("matchers"), f"{where}.matchers")
        combine = _expect_str(
            proposal.get("matcher_combine"),
            f"{where}.matcher_combine",
        )
        if combine not in MATCHER_COMBINES:
            raise DshSchemaError(f"{where}.matcher_combine must be any or all")

        features = _expect_list(proposal.get("features"), f"{where}.features")
        for feature_index, raw_feature in enumerate(features):
            feature_where = f"{where}.features[{feature_index}]"
            feature = _expect_mapping(raw_feature, feature_where)
            _expect_str(feature.get("template"), f"{feature_where}.template")
            _expect_str(feature.get("window"), f"{feature_where}.window")

        counter_examples = _expect_list(
            proposal.get("counter_examples"),
            f"{where}.counter_examples",
        )
        for counter_index, raw_counter in enumerate(counter_examples):
            counter_where = f"{where}.counter_examples[{counter_index}]"
            counter = _expect_mapping(raw_counter, counter_where)
            _expect_str(counter.get("host"), f"{counter_where}.host")
            _expect_str(counter.get("reason"), f"{counter_where}.reason")

        anchors = _expect_mapping(proposal.get("anchors"), f"{where}.anchors")
        for anchor_key in ("pos", "neg", "boundary"):
            _expect_str_list(anchors.get(anchor_key), f"{where}.anchors.{anchor_key}")

        _expect_str_list(proposal.get("evidence_refs"), f"{where}.evidence_refs")
        cost = _expect_mapping(proposal.get("cost"), f"{where}.cost")
        _expect_number(cost.get("llm_calls"), f"{where}.cost.llm_calls", minimum=0)
        _expect_number(cost.get("retrain"), f"{where}.cost.retrain", minimum=0)
        _expect_number(
            proposal.get("confidence"),
            f"{where}.confidence",
            minimum=0,
            maximum=1,
        )

    for index, raw in enumerate(abstentions):
        where = f"abstentions[{index}]"
        abstention = _expect_mapping(raw, where)
        _expect_str(abstention.get("reason"), f"{where}.reason")
        _expect_str_list(
            abstention.get("evidence_refs"),
            f"{where}.evidence_refs",
        )


def _validate_namer(data: Mapping[str, Any]) -> None:
    _require_schema(data, SCHEMA_VERSIONS["namer"])
    status = _expect_str(data.get("status"), "status")
    if status not in {"ok", "abstain"}:
        raise DshSchemaError("status must be 'ok' or 'abstain'")
    if status == "abstain":
        _expect_str(data.get("reason"), "reason")
        return

    for field in ("name", "definition", "axis", "mechanism"):
        _expect_str(data.get(field), field)
    matcher = _expect_mapping(data.get("matcher"), "matcher")
    _validate_matchers(matcher.get("matchers"), "matcher.matchers")
    combine = _expect_str(matcher.get("matcher_combine"), "matcher.matcher_combine")
    if combine not in MATCHER_COMBINES:
        raise DshSchemaError("matcher.matcher_combine must be any or all")

    _expect_str_list(data.get("positive_examples"), "positive_examples")
    counter_examples = _expect_list(
        data.get("counter_examples"),
        "counter_examples",
    )
    if not counter_examples:
        raise DshSchemaError("counter_examples must contain at least one item for status 'ok'")
    for index, raw in enumerate(counter_examples):
        where = f"counter_examples[{index}]"
        counter = _expect_mapping(raw, where)
        _expect_str(counter.get("host"), f"{where}.host")
        _expect_str(counter.get("reason"), f"{where}.reason")
    _expect_str_list(data.get("boundary_examples"), "boundary_examples")
    _expect_number(data.get("confidence"), "confidence", minimum=0, maximum=1)
    reason = data.get("reason")
    if reason is not None:
        _expect_str(reason, "reason", allow_empty=True)


def _validate_reviewer(
    data: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
) -> None:
    _require_schema(data, SCHEMA_VERSIONS["reviewer"])
    label_id = _expect_str(data.get("label_id"), "label_id")
    verdicts = _expect_list(data.get("verdicts"), "verdicts")
    _expect_str(data.get("notes"), "notes", allow_empty=True)

    seen_ids: set[str] = set()
    for index, raw in enumerate(verdicts):
        where = f"verdicts[{index}]"
        verdict = _expect_mapping(raw, where)
        sample_id = _expect_str(verdict.get("sample_id"), f"{where}.sample_id")
        if sample_id in seen_ids:
            raise DshSchemaError(f"{where}.sample_id duplicates {sample_id!r}")
        seen_ids.add(sample_id)
        value = _expect_str(verdict.get("verdict"), f"{where}.verdict")
        if value not in REVIEW_VERDICTS:
            raise DshSchemaError(
                f"{where}.verdict must be one of {sorted(REVIEW_VERDICTS)}"
            )
        _expect_number(
            verdict.get("confidence"),
            f"{where}.confidence",
            minimum=0,
            maximum=1,
        )
        _expect_str(verdict.get("reason"), f"{where}.reason")

    if payload is None:
        return
    payload_label = payload.get("label_id")
    if isinstance(payload_label, str) and payload_label and label_id != payload_label:
        raise DshSchemaError(
            f"label_id {label_id!r} does not match input label_id {payload_label!r}"
        )
    samples = payload.get("samples")
    if isinstance(samples, list):
        expected_ids = [
            sample.get("sample_id")
            for sample in samples
            if isinstance(sample, Mapping) and isinstance(sample.get("sample_id"), str)
        ]
        if expected_ids and seen_ids != set(expected_ids):
            missing = sorted(set(expected_ids) - seen_ids)
            extra = sorted(seen_ids - set(expected_ids))
            raise DshSchemaError(
                "verdict sample ids must match input samples exactly "
                f"(missing={missing}, extra={extra})"
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agentxgb.dsh_agents",
        description="Run one agent-xgb role through DeepSeek Harness headless.",
    )
    parser.add_argument(
        "--role",
        required=True,
        help="role (proposer, namer, reviewer) or full agentxgb-* preset id",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--prompt-file",
        type=Path,
        help="file containing a complete user prompt, passed verbatim",
    )
    source.add_argument(
        "--payload-file",
        type=Path,
        help="file containing a JSON input object to serialize into the role prompt",
    )
    parser.add_argument("--timeout", type=float, default=300, help="timeout in seconds")
    parser.add_argument("--profile", default=None, help="DSH profile name")
    parser.add_argument("--dsh-bin", default=None, help="path or name of the DSH executable")
    parser.add_argument("--workdir", type=Path, default=None, help="DSH working directory")
    parser.add_argument("--log-dir", type=Path, default=None, help="DSH log directory")
    parser.add_argument("--no-validate", action="store_true", help="skip role schema checks")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="print the final assistant text without parsing JSON",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.prompt_file is not None:
            payload: Mapping[str, Any] | str = args.prompt_file.read_text(encoding="utf-8")
        elif args.payload_file is not None:
            raw_payload = args.payload_file.read_text(encoding="utf-8")
            parsed_payload = json.loads(raw_payload, parse_constant=_reject_json_constant)
            if not isinstance(parsed_payload, dict):
                raise DshConfigurationError("--payload-file must contain a JSON object")
            payload = parsed_payload
        else:
            if sys.stdin.isatty():
                parser.error("provide --prompt-file, --payload-file, or pipe a prompt on stdin")
            payload = sys.stdin.read()

        common = {
            "timeout_s": args.timeout,
            "dsh_bin": args.dsh_bin,
            "profile": args.profile,
            "workdir": args.workdir,
            "log_dir": args.log_dir,
        }
        if args.raw:
            text = run_raw(args.role, build_prompt(args.role, payload), **common)
            print(text)
        else:
            data = run_agent(
                args.role,
                payload,
                validate=not args.no_validate,
                **common,
            )
            print(json.dumps(data, ensure_ascii=False, indent=2))
    except (DshError, OSError, json.JSONDecodeError, TypeError) as exc:
        print(f"dsh_agents: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
