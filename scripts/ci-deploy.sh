#!/usr/bin/env bash
# Pause the live worker, copy this checkout to RunPod, then restart uvicorn.
set -euo pipefail

require_secret() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Missing GitHub secret: ${name}" >&2
    exit 1
  fi
}

require_secret RUNPOD_SSH_KEY

if [[ -z "${RUNPOD_HOST:-}" || -z "${RUNPOD_PORT:-}" ]]; then
  echo "Fetching the current RunPod TCP SSH endpoint."
  while IFS= read -r line; do
    key="${line%%=*}"
    value="${line#*=}"
    case "${key}" in
      RUNPOD_HOST|RUNPOD_PORT|RUNPOD_USER)
        export "${key}=${value}"
        ;;
    esac
  done < <(bash "$(dirname "$0")/fetch-runpod-ssh.sh")
fi

require_secret RUNPOD_HOST
require_secret RUNPOD_PORT
if [[ -z "${RUNPOD_USER:-}" ]]; then
  RUNPOD_USER=root
fi

APP_DIR=/workspace/transcriber
KEY_FILE="${HOME}/.ssh/runpod_deploy"
SSH_OPTS=(
  -T
  -i "${KEY_FILE}"
  -p "${RUNPOD_PORT}"
  -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=accept-new
  -o RequestTTY=no
)

mkdir -p "${HOME}/.ssh"
printf '%s\n' "${RUNPOD_SSH_KEY}" > "${KEY_FILE}"
chmod 600 "${KEY_FILE}"

if ! grep -q "BEGIN .*PRIVATE KEY" "${KEY_FILE}"; then
  echo "RUNPOD_SSH_KEY does not look like a private key." >&2
  exit 1
fi

if [[ "${RUNPOD_HOST}" == *ssh.runpod.io* ]]; then
  echo "Resolved host ${RUNPOD_HOST} is RunPod basic SSH, which cannot copy files." >&2
  echo "The pod needs a public IP and 22/tcp so the API can return ssh.direct." >&2
  exit 1
fi

RSYNC_SSH="ssh ${SSH_OPTS[*]}"
REMOTE="${RUNPOD_USER}@${RUNPOD_HOST}"
PREPARED=0
FINISH_STARTED=0
DEPLOY_DONE=0

resume_if_copy_failed() {
  if [[ "${PREPARED}" == 1 && "${FINISH_STARTED}" == 0 && "${DEPLOY_DONE}" == 0 ]]; then
    echo "Copy failed after pause. Resuming the processor." >&2
    ssh "${SSH_OPTS[@]}" "${REMOTE}" \
      "bash '${APP_DIR}/scripts/remote-deploy.sh' resume" || true
  fi
}

trap resume_if_copy_failed EXIT

echo "Checking full SSH access to ${REMOTE} on port ${RUNPOD_PORT}."
probe_output="$(ssh "${SSH_OPTS[@]}" "${REMOTE}" "echo transcriber-ssh-ok" 2>&1 || true)"
if [[ "${probe_output}" != *transcriber-ssh-ok* ]]; then
  echo "${probe_output}" >&2
  echo "SSH reached the host, but remote commands did not run." >&2
  echo "The API SSH endpoint did not accept a remote command. Check that the pod is running with direct TCP SSH." >&2
  exit 1
fi

ssh "${SSH_OPTS[@]}" "${REMOTE}" \
  "command -v rsync >/dev/null || (apt-get update && apt-get install -y rsync)"

ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p '${APP_DIR}/scripts'"

# Copy the deploy script first so pause can run before application files change.
# /workspace is a network volume, so skip owner/group changes that the mount rejects.
rsync -az --no-owner --no-group \
  -e "${RSYNC_SSH}" \
  ./scripts/remote-deploy.sh \
  "${REMOTE}:${APP_DIR}/scripts/remote-deploy.sh"

ssh "${SSH_OPTS[@]}" "${REMOTE}" \
  "bash '${APP_DIR}/scripts/remote-deploy.sh' prepare"
PREPARED=1

rsync -az --no-owner --no-group --delete \
  --exclude '.git/' \
  --exclude '.github/' \
  --exclude '.venv/' \
  --exclude '.env' \
  --exclude '.env.local' \
  --exclude 'data/' \
  --exclude 'models/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude 'uvicorn.pid' \
  --exclude '*.log' \
  -e "${RSYNC_SSH}" \
  ./ "${REMOTE}:${APP_DIR}/"

FINISH_STARTED=1
ssh "${SSH_OPTS[@]}" "${REMOTE}" \
  "bash '${APP_DIR}/scripts/remote-deploy.sh' finish"
DEPLOY_DONE=1
