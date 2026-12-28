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

def as_port(value):
    if value in (None, ""):
        return None
    return int(value)


def runtime_tcp_ssh(pod_doc):
    """Return the public mapping for container port 22/tcp."""
    ports = ((pod_doc.get("runtime") or {}).get("ports") or [])
    for item in ports:
        if str(item.get("type") or "").strip().lower() != "tcp":
            continue
        if as_port(item.get("private")) != 22:
            continue
        mapped_host = str(item.get("ip") or "").strip()
        mapped_port = as_port(item.get("public"))
        if mapped_host and mapped_port:
            return mapped_host, mapped_port
    return "", None


direct = ((pod.get("ssh") or {}).get("direct") or {})
host = str(direct.get("host") or "").strip()
port = as_port(direct.get("port"))
username = (
    str(direct.get("username") or "").strip()
    or os.environ.get("RUNPOD_USER", "").strip()
    or "root"
)
runtime_host, runtime_port = runtime_tcp_ssh(pod)

if host and port:
    if runtime_host and runtime_port and (runtime_host != host or runtime_port != port):
        raise SystemExit(
            "ssh.direct does not match the runtime 22/tcp mapping. "
            f"direct={host}:{port} runtime={runtime_host}:{runtime_port}"
        )
elif runtime_host and runtime_port:
    host, port = runtime_host, runtime_port
else:
    raise SystemExit(
        "Pod has no direct TCP SSH endpoint. Expose 22/tcp and wait until the pod is running."
    )

if host.endswith("ssh.runpod.io"):
    raise SystemExit("RunPod returned the proxy SSH host. Direct TCP SSH is required for deploy.")

print(f"RUNPOD_HOST={host}")
print(f"RUNPOD_PORT={port}")
print(f"RUNPOD_USER={username}")
PY
