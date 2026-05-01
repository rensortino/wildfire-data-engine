#!/usr/bin/env bash
set -euo pipefail

# Setup script for sam3-tracking-engine.
# Installs uv (if missing), syncs Python dependencies, and vendors Meta's SAM3
# repo next to the source files so `from sam3.model_builder import ...` resolves.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAM3_DIR="${REPO_ROOT}/sam3"
SAM3_REPO_URL="https://github.com/facebookresearch/sam3.git"

log() { printf '\033[1;34m[setup]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[setup]\033[0m %s\n' "$*" >&2; }

if ! command -v uv >/dev/null 2>&1; then
    log "uv not found — installing via the official installer"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # shellcheck disable=SC1091
    if [ -f "${HOME}/.local/bin/env" ]; then
        . "${HOME}/.local/bin/env"
    fi
    export PATH="${HOME}/.local/bin:${PATH}"
fi

if ! command -v uv >/dev/null 2>&1; then
    err "uv installation failed — add \$HOME/.local/bin to PATH and re-run"
    exit 1
fi

log "uv: $(uv --version)"

cd "${REPO_ROOT}"

log "syncing Python dependencies (uv sync)"
uv sync

if [ -d "${SAM3_DIR}/.git" ]; then
    log "sam3 already cloned at ${SAM3_DIR} — pulling latest"
    git -C "${SAM3_DIR}" pull --ff-only || log "warning: could not fast-forward sam3 (continuing)"
elif [ -e "${SAM3_DIR}" ]; then
    log "warning: ${SAM3_DIR} exists but is not a git checkout — skipping clone"
else
    log "cloning SAM3 into ${SAM3_DIR}"
    git clone --depth 1 "${SAM3_REPO_URL}" "${SAM3_DIR}"
fi

if [ -f "${SAM3_DIR}/pyproject.toml" ] || [ -f "${SAM3_DIR}/setup.py" ]; then
    log "installing sam3 into the project venv"
    uv pip install -e "${SAM3_DIR}"
fi

log "done. activate with: source .venv/bin/activate  (or use 'uv run ...')"
