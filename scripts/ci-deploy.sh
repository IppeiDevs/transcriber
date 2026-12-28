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
require_secret RUNPOD_HOST
require_secret RUNPOD_USER
require_secret RUNPOD_PORT

APP_DIR=/workspace/transcriber
KEY_FILE="${HOME}/.ssh/runpod_deploy"
SSH_OPTS=(
  -i "${KEY_FILE}"
  -p "${RUNPOD_PORT}"
  -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=accept-new
)

mkdir -p "${HOME}/.ssh"
printf '%s\n' "${RUNPOD_SSH_KEY}" > "${KEY_FILE}"
chmod 600 "${KEY_FILE}"

if ! grep -q "BEGIN .*PRIVATE KEY" "${KEY_FILE}"; then
  echo "RUNPOD_SSH_KEY does not look like a private key." >&2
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

ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p '${APP_DIR}/scripts'"

# Copy the deploy script first so pause can run before application files change.
rsync -az \
  -e "${RSYNC_SSH}" \
  ./scripts/remote-deploy.sh \
  "${REMOTE}:${APP_DIR}/scripts/remote-deploy.sh"

ssh "${SSH_OPTS[@]}" "${REMOTE}" \
  "bash '${APP_DIR}/scripts/remote-deploy.sh' prepare"
PREPARED=1

rsync -az --delete \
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
