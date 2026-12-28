#!/usr/bin/env bash
# Resolve the current pod's direct TCP SSH host, port, and username.
set -euo pipefail

require_secret() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Missing GitHub secret: ${name}" >&2
    exit 1
  fi
}

require_secret RUNPOD_AUTH_TOKEN
require_secret RUNPOD_ID

api_url="https://api.runpod.io/v2/pods/${RUNPOD_ID}"
response_file="$(mktemp)"
trap 'rm -f "${response_file}"' EXIT

http_code="$(
  curl -sS -o "${response_file}" -w '%{http_code}' \
    --url "${api_url}" \
    --header "Authorization: Bearer ${RUNPOD_AUTH_TOKEN}"
)"

if [[ "${http_code}" != "200" ]]; then
  echo "RunPod API request failed with HTTP ${http_code}." >&2
  exit 1
fi

python3 - "${response_file}" <<'PY'
import json
import os
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    pod = json.load(handle)

status = str(pod.get("status") or "")
if status != "RUNNING":
    raise SystemExit(f"Pod status is {status or 'unknown'}. Start the pod before deploying.")

direct = ((pod.get("ssh") or {}).get("direct") or {})
host = str(direct.get("host") or "").strip()
port = direct.get("port")
username = (
    str(direct.get("username") or "").strip()
    or os.environ.get("RUNPOD_USER", "").strip()
    or "root"
)

if not host or port in (None, ""):
    raise SystemExit(
        "Pod has no direct TCP SSH endpoint. Expose 22/tcp and wait until the pod is running."
    )

if host.endswith("ssh.runpod.io"):
    raise SystemExit("RunPod returned the proxy SSH host. Direct TCP SSH is required for deploy.")

print(f"RUNPOD_HOST={host}")
print(f"RUNPOD_PORT={port}")
print(f"RUNPOD_USER={username}")
PY
