#!/usr/bin/env bash
# Pause the GPU worker, install app packages, restart uvicorn, then resume.
# Usage:
#   bash scripts/remote-deploy.sh           # prepare + finish
#   bash scripts/remote-deploy.sh prepare   # pause and wait until ready
#   bash scripts/remote-deploy.sh finish    # install, restart, resume
#   bash scripts/remote-deploy.sh resume    # resume after a failed copy
set -euo pipefail

APP_DIR=/workspace/transcriber
PYTHON="${APP_DIR}/.venv/bin/python"
PID_FILE="${APP_DIR}/uvicorn.pid"
LOG_FILE="${APP_DIR}/uvicorn.log"
HEALTH_URL="http://127.0.0.1:8000/health"
PROCESSOR_URL="http://127.0.0.1:8000/processor"
MODE="${1:-all}"

PAUSED_BY_DEPLOY=0
SERVER_STOPPED=0
DEPLOY_OK=0

cd "${APP_DIR}"

export_if_missing() {
  local key="$1"
  local value="$2"
  if [[ -z "${key}" ]]; then
    return
  fi
  if [[ -z "${!key:-}" && -n "${value}" ]]; then
    export "${key}=${value}"
  fi
}

# True SSH on RunPod does not inherit pod env vars. Load them before reading secrets.
load_runtime_env() {
  if [[ -f /etc/rp_environment ]]; then
    set -a
    # shellcheck disable=SC1091
    source /etc/rp_environment
    set +a
  fi

  if [[ -r /proc/1/environ ]]; then
    local entry key value
    while IFS= read -r -d '' entry; do
      key="${entry%%=*}"
      value="${entry#*=}"
      if [[ "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
        export_if_missing "${key}" "${value}"
      fi
    done < /proc/1/environ
  fi
}

read_env() {
  local key="$1"
  local value="${!key:-}"
  local line=""

  if [[ -n "${value}" ]]; then
    printf '%s' "${value}"
    return
  fi

  if [[ ! -f "${APP_DIR}/.env" ]]; then
    return
  fi

  line="$(grep -E "^${key}=" "${APP_DIR}/.env" | tail -n 1 || true)"
  line="${line#*=}"
  line="${line%$'\r'}"
  if [[ "${line}" =~ ^\".*\"$ ]]; then
    line="${line:1:-1}"
  elif [[ "${line}" =~ ^\'.*\'$ ]]; then
    line="${line:1:-1}"
  fi
  printf '%s' "${line}"
}

load_runtime_env

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing ${PYTHON}. Install the server with deploy-runpod.md before the first CI deploy." >&2
  exit 1
fi

API_KEY="$(read_env API_KEY)"
AUTH_ARGS=()
if [[ -n "${API_KEY}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${API_KEY}")
fi

server_up() {
  curl -fsS "${HEALTH_URL}" >/dev/null 2>&1
}

port_in_use() {
  if command -v ss >/dev/null 2>&1; then
    ss -lptn "sport = :8000" | grep -q ":8000"
    return
  fi
  server_up
}

json_field() {
  local payload="$1"
  local field="$2"
  "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1], ""))' "${field}" <<<"${payload}"
}

wait_for_health() {
  local attempt payload status loaded mongo
  for attempt in $(seq 1 120); do
    if payload="$(curl -fsS "${HEALTH_URL}" 2>/dev/null)"; then
      status="$(json_field "${payload}" status)"
      loaded="$(json_field "${payload}" diarization_loaded)"
      mongo="$(json_field "${payload}" mongodb_connected)"
      if [[ "${status}" == "ok" && "${loaded}" == "True" && "${mongo}" == "True" ]]; then
        echo "Health check passed."
        return 0
      fi
    fi
    sleep 5
  done
  echo "The transcriber did not become healthy after restart." >&2
  if [[ -f "${LOG_FILE}" ]]; then
    echo "Last uvicorn log lines:" >&2
    tail -n 40 "${LOG_FILE}" >&2 || true
  fi
  return 1
}

resume_if_paused_by_deploy() {
  if [[ "${PAUSED_BY_DEPLOY}" == 1 ]] && server_up; then
    echo "Resuming the processor after a failed deploy."
    curl -fsS -X POST "${PROCESSOR_URL}/resume" "${AUTH_ARGS[@]}" >/dev/null || true
  fi
}

cleanup() {
  if [[ "${DEPLOY_OK}" == 1 ]]; then
    return
  fi
  if [[ "${SERVER_STOPPED}" == 1 ]] && ! server_up; then
    echo "Deploy failed after stop. Starting uvicorn again and leaving the processor paused." >&2
    start_server || true
    return
  fi
  if [[ "${SERVER_STOPPED}" == 0 ]]; then
    resume_if_paused_by_deploy
  fi
}

trap cleanup EXIT

stop_server() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(tr -d '[:space:]' < "${PID_FILE}")"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" || true
    fi
    rm -f "${PID_FILE}"
  fi

  # Match both the CI absolute path and a manual `.venv/bin/python -m uvicorn ...` start.
  pkill -f "[.]venv/bin/python -m uvicorn app.main:app" || true

  local attempt
  for attempt in $(seq 1 30); do
    if ! port_in_use; then
      SERVER_STOPPED=1
      return 0
    fi
    sleep 1
  done

  pkill -9 -f "[.]venv/bin/python -m uvicorn app.main:app" || true
  sleep 2
  if port_in_use; then
    echo "uvicorn is still running on port 8000." >&2
    return 1
  fi
  SERVER_STOPPED=1
}

start_server() {
  # Detach fully so a GitHub Actions SSH session can close without killing uvicorn.
  if command -v setsid >/dev/null 2>&1; then
    setsid "${PYTHON}" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 \
      >> "${LOG_FILE}" 2>&1 < /dev/null &
  else
    nohup "${PYTHON}" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 \
      >> "${LOG_FILE}" 2>&1 < /dev/null &
  fi
  echo $! > "${PID_FILE}"
}

pause_and_wait() {
  if ! server_up; then
    echo "The transcriber is not running. Deploy will start it."
    return 0
  fi

  echo "Pausing the processor before deploy."
  if ! curl -fsS -X POST "${PROCESSOR_URL}/pause" "${AUTH_ARGS[@]}" >/dev/null; then
    echo "Could not pause the processor. The live server needs /processor and a matching API_KEY." >&2
    return 1
  fi
  PAUSED_BY_DEPLOY=1

  local ready="" payload attempt
  for attempt in $(seq 1 180); do
    payload="$(curl -fsS "${PROCESSOR_URL}" "${AUTH_ARGS[@]}")"
    ready="$(json_field "${payload}" ready_to_deploy)"
    if [[ "${ready}" == "True" ]]; then
      echo "Processor is ready to deploy."
      return 0
    fi
    sleep 5
  done

  echo "The current transcription did not finish in time. Leaving the server running." >&2
  return 1
}

install_requirements_if_needed() {
  local hash_file="${APP_DIR}/.venv/.requirements.sha256"
  local current_hash
  local previous_hash=""

  current_hash="$(sha256sum requirements.txt | awk '{print $1}')"
  if [[ -f "${hash_file}" ]]; then
    previous_hash="$(tr -d '[:space:]' < "${hash_file}")"
  fi

  if [[ "${current_hash}" == "${previous_hash}" ]] && "${PYTHON}" -c "import fastapi, uvicorn, whisperx, pymongo, boto3, httpx" >/dev/null 2>&1; then
    echo "requirements.txt is unchanged and packages are already installed. Skipping pip."
  else
    echo "Installing application packages."
    "${PYTHON}" -m pip install --disable-pip-version-check -r requirements.txt
    printf '%s\n' "${current_hash}" > "${hash_file}"
  fi

  "${PYTHON}" - <<'PY'
import torch

version = torch.__version__
cuda_ok = torch.cuda.is_available()
print(f"torch {version}; cuda {cuda_ok}")
if (not cuda_ok) or ("+cu" not in version):
    raise SystemExit("PyTorch is not the CUDA build. Reinstall torch==2.8.0+cu128 before deploying.")
PY
}

prepare() {
  pause_and_wait
}

finish() {
  if server_up; then
    local payload ready
    payload="$(curl -fsS "${PROCESSOR_URL}" "${AUTH_ARGS[@]}")"
    ready="$(json_field "${payload}" ready_to_deploy)"
    if [[ "${ready}" != "True" ]]; then
      pause_and_wait
    else
      PAUSED_BY_DEPLOY=1
    fi
  fi

  install_requirements_if_needed

  echo "Restarting uvicorn."
  stop_server
  start_server
  wait_for_health

  echo "Resuming the processor."
  curl -fsS -X POST "${PROCESSOR_URL}/resume" "${AUTH_ARGS[@]}" >/dev/null
  echo "Deploy finished."
}

case "${MODE}" in
  prepare)
    prepare
    ;;
  finish)
    finish
    ;;
  resume)
    if server_up; then
      echo "Resuming the processor."
      curl -fsS -X POST "${PROCESSOR_URL}/resume" "${AUTH_ARGS[@]}" >/dev/null
    fi
    ;;
  all)
    prepare
    finish
    ;;
  *)
    echo "Usage: bash scripts/remote-deploy.sh [prepare|finish|resume]" >&2
    exit 1
    ;;
esac

DEPLOY_OK=1
