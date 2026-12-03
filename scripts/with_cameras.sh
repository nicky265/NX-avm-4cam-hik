#!/usr/bin/env bash
# Serialize access to the four Hikrobot cameras across parallel agents.
# Usage: scripts/with_cameras.sh ./build-dir/hik_quad_live --duration 5 ...
# Waits up to 300 s for the lock; exits 75 if the lock is busy.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo "usage: $0 <command> [args...]" >&2
  exit 64
fi
exec flock -w 300 /tmp/hikq-cam.lock "$@"
