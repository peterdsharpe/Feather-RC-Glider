#!/bin/bash
# All solves of feather/review/sweeps.py on a Slurm cluster, and what they give in designs/review/sweeps.json here, in one command:
#   HOST=login-node ROOT=folder/there BIN=environment/there/bin SBATCH='-A account -p partition -q qos' feather/review/sweeps_cluster.sh [parts, 8]
# The repository goes to ROOT, without .git, environments and build/. Each part is a job of its own with a share of the sweeps, the last one the changes of the
# finished design: a node that fails, or a job that is preempted, takes only its part along, and the command given again does only what is not done. One solve holds
# 10 GB for 20 to 80 minutes, and there are about 460 of them: with 8 parts of 30 at a time, about 2.5 hours.
set -eo pipefail
: "${HOST:?}" "${ROOT:?}" "${BIN:?}"
N=${1:-8}; cd "$(dirname "$0")/../.."
again() { for k in 10 30 60 120 300; do "$@" && return 0; sleep $k; done; return 1; }  # Login nodes refuse a connection now and then
again rsync -a --exclude .git --exclude .venv --exclude .scratch --exclude /build --exclude __pycache__ ./ "$HOST:$ROOT/"
JOB=$(ssh "$HOST" "cd $ROOT && mkdir -p build/runs/logs && cat > build/runs/part.sh && sbatch --parsable $SBATCH -J feather-sweeps --array=1-$((N + 1)) --requeue -N 1 -n 1 -c 30 --mem=400G -t 4:00:00 -o build/runs/logs/%A_%a.out build/runs/part.sh" <<END
#!/bin/bash
cd $ROOT; export PATH=$BIN:\$PATH PYTHONPATH=. MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ulimit -v 40000000  # [kB] A solve that runs away with the memory ends alone
if [ \$SLURM_ARRAY_TASK_ID -gt $N ]; then python -W ignore -m feather.review.sweeps changes --workers 17; else python -W ignore -m feather.review.sweeps run \$SLURM_ARRAY_TASK_ID/$N --workers 30; fi
END
)
JOB=${JOB%%;*}; echo "job $JOB on $HOST, in $ROOT; its logs in build/runs/logs there"
until STATES=$(ssh "$HOST" "sacct -X -n -P -j $JOB -o State"); [ -n "$STATES" ] && ! grep -qE 'PENDING|RUNNING|REQUEUED|COMPLETING' <<< "$STATES"; do sleep 300; done
sort <<< "$STATES" | uniq -c
mkdir -p build/runs; again rsync -a "$HOST:$ROOT/build/runs/" build/runs/
PYTHONPATH=. "${PYTHON:-python}" -W ignore -m feather.review compute sweeps
