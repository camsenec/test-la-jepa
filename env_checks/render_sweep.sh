#!/bin/bash
# Render sweep (environment check): plain scene then synthetic 3DGS backgrounds of increasing size.
cd "$(dirname "$0")"  # outputs go to env_checks/runs
source "${ISAACSIM_VENV:-$HOME/dev/isaacsim/env_isaacsim}/bin/activate"
export OMNI_KIT_ACCEPT_EULA=YES
D="$(cd .. && pwd)/data/synthetic_splats"
for tag in ${TAGS:-plain 500k 1000k 2000k 4000k}; do
  if [ $tag = plain ]; then extra=""; else extra="--splat-usd $D/room_$tag.usdz"; fi
  /usr/bin/time -f "MAXRSS_KB %M WALL_S %e" timeout 900 python check_piper_cameras_3dgs.py --out runs/$tag $extra > runs/$tag.log 2>&1
  echo "$tag exit=$?"; grep -h "MAXRSS_KB" runs/$tag.log
  sleep 3; if pgrep -f check_piper_cameras_3dgs.py >/dev/null; then echo "WARN leftover process"; fi
done
