#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DSH_BIN="${AGENTXGB_DSH_BIN:-${DSH_BIN:-/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh}}"
PROFILE="${AGENTXGB_DSH_PROFILE:-agentxgb}"
DSH_HOME_DIR="${DSH_HOME:-${HOME}/.dsh}"
BUNDLE_DIR="${ROOT}/dsh/agentxgb-bundle"
BUNDLE_NAME="@agentxgb/dsh-bundle"
PROFILE_DIR="${DSH_HOME_DIR}/profiles/${PROFILE}"

if [[ ! -x "${DSH_BIN}" ]]; then
  echo "[dsh_setup] ERROR: DSH executable not found or not executable: ${DSH_BIN}" >&2
  exit 1
fi

if [[ ! -f "${BUNDLE_DIR}/package.json" || ! -f "${BUNDLE_DIR}/cordis.patch.yml" ]]; then
  echo "[dsh_setup] ERROR: bundle is incomplete: ${BUNDLE_DIR}" >&2
  exit 1
fi

case "${PROFILE}" in
  desktop|web|acp|headless)
    echo "[dsh_setup] ERROR: refusing to modify shipped profile '${PROFILE}'" >&2
    echo "[dsh_setup] Use a dedicated custom profile such as 'agentxgb'." >&2
    exit 1
    ;;
esac

if [[ ! -f "${PROFILE_DIR}/package.json" ]]; then
  echo "[dsh_setup] Creating dedicated DSH profile '${PROFILE}' from the headless template..."
  "${DSH_BIN}" --profile "${PROFILE}" --from-default-profile headless --dump-config >/dev/null
fi

if ! grep -q '"@deepseek-ai/dsh-headless"' "${PROFILE_DIR}/package.json"; then
  echo "[dsh_setup] ERROR: profile '${PROFILE}' exists but is not based on the shipped headless template." >&2
  echo "[dsh_setup] Refusing to modify it; choose a fresh AGENTXGB_DSH_PROFILE name." >&2
  exit 1
fi

echo "[dsh_setup] Installing @agentxgb/dsh-bundle into profile '${PROFILE}'..."
export npm_config_update_notifier=false
export pnpm_config_update_notifier=false
export PNPM_UPDATE_NOTIFIER=false
export NO_UPDATE_NOTIFIER=1
"${DSH_BIN}" plugin --profile "${PROFILE}" add "${BUNDLE_DIR}"

if ! python3 - "${PROFILE_DIR}/package.json" "${BUNDLE_NAME}" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bundles = manifest.get("dsh", {}).get("profile", {}).get("bundles", [])
raise SystemExit(0 if sys.argv[2] in bundles else 1)
PY
then
  echo "[dsh_setup] Bundle dependency exists but is not enabled; reinstalling to register its layer..."
  "${DSH_BIN}" plugin --profile "${PROFILE}" remove "${BUNDLE_NAME}" >/dev/null
  "${DSH_BIN}" plugin --profile "${PROFILE}" add "${BUNDLE_DIR}" >/dev/null
fi

CONFIG_FILE="$(mktemp)"
trap 'rm -f "${CONFIG_FILE}"' EXIT
"${DSH_BIN}" --profile "${PROFILE}" --dump-config >"${CONFIG_FILE}"

python3 - "${CONFIG_FILE}" <<'PY'
import sys
from pathlib import Path

config = Path(sys.argv[1]).read_text(encoding="utf-8")
required = {
    "provider Qoder": "Qoder",
    "baseURL": "http://127.0.0.1:3425/v1",
    "credential reference": "AGENTXGB_API_KEY",
    "model": "qoder-cn/dfmodel",
    "reasoning effort": "reasoningEffort: high",
    "proposer preset": "id: agentxgb-proposer",
    "namer preset": "id: agentxgb-namer",
    "reviewer preset": "id: agentxgb-reviewer",
    "preset binder": "agentxgb-preset-binder",
}
missing = [name for name, needle in required.items() if needle not in config]
if missing:
    print(
        "[dsh_setup] ERROR: composed profile is missing: " + ", ".join(missing),
        file=sys.stderr,
    )
    raise SystemExit(1)
print("[dsh_setup] Verified composed route: Qoder / qoder-cn/dfmodel / high")
print("[dsh_setup] Verified presets: agentxgb-proposer, agentxgb-namer, agentxgb-reviewer")
PY

echo "[dsh_setup] OK. Profile '${PROFILE}' is ready."
echo "[dsh_setup] The bundle reads AGENTXGB_API_KEY from the environment; use the literal value 'magpie'."
echo "[dsh_setup] Run: scripts/dsh_smoke.sh"
