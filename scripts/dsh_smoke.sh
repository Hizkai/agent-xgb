#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DSH_BIN="${AGENTXGB_DSH_BIN:-${DSH_BIN:-/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh}}"
PROFILE="${AGENTXGB_DSH_PROFILE:-agentxgb}"
DSH_HOME_DIR="${DSH_HOME:-${HOME}/.dsh}"
export AGENTXGB_API_KEY="magpie"
export AGENTXGB_PRESET="${AGENTXGB_PRESET:-agentxgb-namer}"

if [[ ! -x "${DSH_BIN}" ]]; then
  echo "[dsh_smoke] ERROR: DSH executable not found or not executable: ${DSH_BIN}" >&2
  exit 1
fi

CONFIG_FILE="$(mktemp)"
PROMPT_FILE="$(mktemp)"
OUT_FILE="$(mktemp)"
ERR_FILE="$(mktemp)"
trap 'rm -f "${CONFIG_FILE}" "${PROMPT_FILE}" "${OUT_FILE}" "${ERR_FILE}"' EXIT

"${DSH_BIN}" --profile "${PROFILE}" --dump-config >"${CONFIG_FILE}"
python3 - "${CONFIG_FILE}" <<'PY'
import sys
from pathlib import Path

config = Path(sys.argv[1]).read_text(encoding="utf-8")
required = [
    "Qoder",
    "http://127.0.0.1:3425/v1",
    "AGENTXGB_API_KEY",
    "qoder-cn/dfmodel",
    "reasoningEffort: high",
    "id: agentxgb-namer",
]
missing = [needle for needle in required if needle not in config]
if missing:
    print(
        "[dsh_smoke] ERROR: composed config is missing: " + ", ".join(missing),
        file=sys.stderr,
    )
    raise SystemExit(1)
print("[dsh_smoke] composed_config_check: ok")
print("[dsh_smoke] route_config: provider=Qoder model=qoder-cn/dfmodel reasoningEffort=high")
PY

cat >"${PROMPT_FILE}" <<'EOF'
Process this agent-xgb input for role namer (agentxgb-namer) according to your role contract.

INPUT JSON:
{
  "schema_version": "agentxgb.namer.input.v1",
  "task_id": "dsh-smoke",
  "hosts": ["example-shop.com", "marketplace.test"],
  "evidence": [
    {
      "host": "example-shop.com",
      "g": 0.42,
      "h": 0.11,
      "n": 1200,
      "enrichment": 3.5,
      "note": "synthetic smoke-test evidence only"
    }
  ],
  "counterexample_candidates": ["marketplace.test"]
}

Return only the JSON object required by your role contract.
EOF

START_NS="$(python3 -c 'import time; print(time.time_ns())')"
set +e
"${DSH_BIN}" --profile "${PROFILE}" --json --permission-mode read-only --approval-policy never - \
  <"${PROMPT_FILE}" >"${OUT_FILE}" 2>"${ERR_FILE}"
EXIT_CODE=$?
set -e
END_NS="$(python3 -c 'import time; print(time.time_ns())')"

python3 - "${OUT_FILE}" "${ERR_FILE}" "${EXIT_CODE}" "${START_NS}" "${END_NS}" "${PROFILE}" "${DSH_HOME_DIR}" <<'PY'
import json
import os
import sys
from pathlib import Path

out_path, err_path, rc_raw, start_raw, end_raw, profile, dsh_home = sys.argv[1:]
returncode = int(rc_raw)
elapsed_s = (int(end_raw) - int(start_raw)) / 1_000_000_000
stdout = Path(out_path).read_text(encoding="utf-8", errors="replace")
stderr = Path(err_path).read_text(encoding="utf-8", errors="replace")
preset = os.environ.get("AGENTXGB_PRESET", "")

def fail(message: str) -> None:
    print(f"[dsh_smoke] profile: {profile}")
    print(f"[dsh_smoke] preset: {preset}")
    print(f"[dsh_smoke] exit_code: {returncode}")
    print(f"[dsh_smoke] elapsed_s: {elapsed_s:.3f}")
    print(f"[dsh_smoke] ERROR: {message}", file=sys.stderr)
    if stderr.strip():
        tail = "\n".join(stderr.strip().splitlines()[-20:])
        print("[dsh_smoke] stderr tail:", file=sys.stderr)
        print(tail, file=sys.stderr)
    print("[dsh_smoke] smoke: FAIL")
    raise SystemExit(1)

if returncode != 0:
    fail(f"DSH exited with code {returncode}")

events = []
for line_no, line in enumerate(stdout.splitlines(), start=1):
    if not line.strip():
        continue
    try:
        event = json.loads(line)
    except json.JSONDecodeError as exc:
        fail(f"stdout line {line_no} is not JSON: {exc}")
    if not isinstance(event, dict):
        fail(f"stdout line {line_no} is not a JSON object")
    events.append(event)

finals = [event for event in events if event.get("type") == "final"]
if len(finals) != 1 or events[-1].get("type") != "final":
    fail("event stream did not contain exactly one terminal final event")
final = finals[0]
reason = final.get("reason")
if not isinstance(reason, dict) or reason.get("kind") != "completed":
    fail(f"turn did not complete: {reason!r}")

text = final.get("text")
if not isinstance(text, str):
    fail("final event has no string text")
try:
    response = json.loads(text.strip())
except json.JSONDecodeError as exc:
    fail(f"assistant response is not strict JSON: {exc}; text={text[:300]!r}")
if not isinstance(response, dict):
    fail("assistant response is not a JSON object")
if response.get("schema_version") != "agentxgb.namer.v1":
    fail(f"unexpected schema_version: {response.get('schema_version')!r}")
if response.get("status") not in {"ok", "abstain"}:
    fail(f"unexpected namer status: {response.get('status')!r}")

snippet = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
if len(snippet) > 600:
    snippet = snippet[:597] + "..."

print(f"[dsh_smoke] profile: {profile}")
print(f"[dsh_smoke] preset: {preset}")
print(f"[dsh_smoke] session_id: {final.get('sessionId')}")
print(f"[dsh_smoke] exit_code: {returncode}")
print(f"[dsh_smoke] elapsed_s: {elapsed_s:.3f}")
print("[dsh_smoke] final_reason: completed")

session_id = final.get("sessionId")
projection_path = (
    Path(dsh_home)
    / "storages"
    / "session_projcache"
    / "sessions"
    / f"{session_id}.json"
)
if not projection_path.is_file():
    fail(f"session projection cache was not found: {projection_path}")
try:
    projection = json.loads(projection_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    fail(f"session projection cache is unreadable: {exc}")
rows = projection.get("record", {}).get("rows", {})
selected_preset = rows.get("agentPreset", {}).get("val")
model_selection = rows.get("modelSelection", {}).get("val", {}).get("lastUsed")
expected_model = {
    "provider": "Qoder",
    "model": "qoder-cn/dfmodel",
    "reasoningEffort": "high",
}
if selected_preset != preset:
    fail(f"session preset is {selected_preset!r}, expected {preset!r}")
if not isinstance(model_selection, dict):
    fail(f"session model selection is missing: {model_selection!r}")
if model_selection != expected_model:
    fail(f"session model selection is {model_selection!r}, expected {expected_model!r}")
tools_tokens = (
    rows.get("contextBreakdown", {})
    .get("val", {})
    .get("breakdown", {})
    .get("toolsTokens")
)
system_complete = rows.get("systemSections", {}).get("val", {}).get("complete")

print(f"[dsh_smoke] verified_preset: {selected_preset}")
print(
    "[dsh_smoke] verified_model: "
    f"provider={model_selection['provider']} model={model_selection['model']} "
    f"reasoningEffort={model_selection['reasoningEffort']}"
)
print(f"[dsh_smoke] verified_system_complete: {system_complete}")
print(f"[dsh_smoke] verified_tools_tokens: {tools_tokens}")
print(f"[dsh_smoke] response_snippet: {snippet}")
print("[dsh_smoke] smoke: PASS")
PY
