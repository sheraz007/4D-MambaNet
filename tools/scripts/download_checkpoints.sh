#!/usr/bin/env bash
# Download the released checkpoints from the GitHub Releases v1.0 and v1.1 into checkpoints/ and verify the SHA256.
# v1.0: 4D-MambaNet (VoD, TJ4DRadSet) and Radar M3-Net (repro.) on VoD
# v1.1: Radar M3-Net (repro.) on TJ4DRadSet, Radar M3-Net without RCS and without a sequence mixer on VoD
# Usage: bash tools/scripts/download_checkpoints.sh [v1.0|v1.1]     (default: both)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BASE="${BASE_URL:-https://github.com/sheraz007/4D-MambaNet/releases/download}"
OUT="${ROOT}/checkpoints"
mkdir -p "${OUT}"
for TAG in ${1:-v1.0 v1.1}; do
  case "${TAG}" in
    v1.0) LIST="${ROOT}/checkpoints.sha256" ;;
    v1.1) LIST="${ROOT}/checkpoints_v1.1.sha256" ;;
    *) echo "unknown release ${TAG} (use v1.0 or v1.1)"; exit 1 ;;
  esac
  while read -r hash name; do
    [[ -z "${name:-}" ]] && continue
    if [[ ! -f "${OUT}/${name}" ]]; then
      echo "Fetching ${name} (${TAG}) ..."
      curl -L --fail -o "${OUT}/${name}.part" "${BASE}/${TAG}/${name}" && mv "${OUT}/${name}.part" "${OUT}/${name}"
    fi
  done < "${LIST}"
  (cd "${OUT}" && sha256sum -c "${LIST}")
done
echo "OK → ${OUT}"
