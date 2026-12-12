#!/usr/bin/env bash
# research/setup_clearvoice.sh - Bootstrap ClearVoice (Alibaba
# modelscope/ClearerVoice-Studio, Apache-2.0) into the shared research venv
# at research/venvs/shared so the mossformer2-se-48k subprocess runner can
# import it. Idempotent: re-running re-installs nothing already present.
#
# The ClearVoice PyPI-published package does not exist; it is installed from
# the upstream GitHub sdist (subdirectory=clearvoice) with uv, which is the
# repo-sanctioned installer (raw pip torch downloads are pathologically slow).
#
# Context override (track C, 2026-12-12): the single shared research venv
# research/venvs/shared is used first. Only if a real dependency conflict
# appears should an isolated research/venvs/clearvoice be created instead
# (record the reason in research/LICENSES.md and research/CANDIDATES.md).
#
# Environment: VENV_PY  (interpreter to install into; default
#                research/venvs/shared/bin/python)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${VENV_PY:-$ROOT_DIR/research/venvs/shared/bin/python}"
if [ ! -x "$VENV_PY" ]; then
  echo "[!] research venv python not found: $VENV_PY" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[!] uv is required to install ClearVoice (see AGENTS.md: uv only, never raw pip)" >&2
  exit 1
fi

echo "[*] installing ClearVoice into $VENV_PY"
uv pip install --python "$VENV_PY" \
  'git+https://github.com/modelscope/ClearerVoice-Studio.git#subdirectory=clearvoice'

echo "[*] ClearVoice ready: $VENV_PY"
"$VENV_PY" -c "import clearvoice; print('clearvoice', clearvoice.__version__)"
