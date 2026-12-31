#!/bin/bash
# On a cluster node: wind.py's terrain and its twelve cases, all at once.
E=.scratch/env; uv venv -q -p 3.12 $E && uv pip install -q -p $E numpy scipy numba rasterio || exit 1
unset PYTHONPATH; export OMP_NUM_THREADS=${T:-6} NUMBA_NUM_THREADS=${T:-6}
[ -f .scratch/wind/terrain.npz ] || $E/bin/python sim/world/wind.py terrain || exit 1
for c in ${@:-wind0 wind45 wind90 wind135 wind180 wind225 wind270 wind315 sun8.5 sun12.5 sun16.5 night}; do $E/bin/python sim/world/wind.py $c > .scratch/wind/$c.log 2>&1 & done; wait
tail -n 2 .scratch/wind/*.log; rm -rf $E
