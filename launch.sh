#!/bin/bash
set -eo pipefail
umask 0002
source /usr/local/Ascend/ascend-toolkit/set_env.sh
kind=perf
if [[ -f /runbench/timer.enabled ]]; then kind=timer; fi
export PYTHONPATH="/job/installed/$kind:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/job/installed/$kind/deep_ep/.libs:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONWARNINGS=ignore::SyntaxWarning XDG_CACHE_HOME=/tmp/runtime-cache
export SHMEM_LOG_LEVEL=ERROR SHMEM_LOG_TO_STDOUT=1 HCCL_CONNECT_TIMEOUT=300 SHMEM_UDMA_CONNECT_TIMEOUT_MS=300000
export GLOO_SOCKET_IFNAME=__DATA_IFACE__ TORCH_GLOO_LAZY_INIT=1
unset HCCL_SOCKET_IFNAME DEEPEP_MEGAMOE_LAUNCH_BARRIER
cd /runbench
if [[ $1 == probe ]]; then
    test ! -e /dev/davinci_manager
    test -w /out
    cd /job && sha256sum -c wheels/$kind/SHA256SUMS
    cd /runbench
    exec python -B worker.py --probe
fi
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_PROCESS_LOG_PATH="/out/ascend_node_$NODE_RANK"
mkdir -p "$ASCEND_PROCESS_LOG_PATH"
work="/out/work_node_$NODE_RANK"
mkdir -p "$work"
cd "$work"
test -w . && test -w /out || exit 71
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:$((MASTER_PORT+1))"
set -u
case_name=$1
mode=$2
cap=$3
args=(--seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8
    --seed 20260825 --routing-mode balanced --data-profile random
    --weight-quant 2d --routed-master-dtype bf16 --weight-grad-dtype bf16 --weight-grad-out
    --fuse-shared-and-redispatch --shared-precision mxfp8 --save-shared-gate-up
    --save-gmm1-output mxfp8 --no-save-dispatched-x
    --shared-activation swiglu --swiglu-limit 0 --routed-scaling-factor 1
    --topk-weight-dtype bf16 --topk-weight-values bf16-rounded
    --forward-dispatch udma --forward-combine udma --backward-redispatch udma
    --backward-dispatch udma --backward-combine udma
    --routes "/runbench/routes/$case_name.npy" --max-recv-tokens "$cap" --output /out
    )
if [[ $kind == timer ]]; then
    args+=(--timer --kernel-benchmark device --warmup 0 --loops 1)
else
    args+=(--warmup 5 --loops 30)
fi
case "$mode" in
    native) ;;
    fixed) args+=(--flexbal --flexbal-fixed-owner --flexbal-proportional --compare-fixed-dw);;
    on) args+=(--flexbal --flexbal-proportional --compare-fixed-dw);;
    *) exit 2;;
esac
printf '%q ' "${args[@]}" > "/out/launch_$NODE_RANK.txt"
exec python -B -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node=8 --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --rdzv-conf timeout=300 --max-restarts=0 /runbench/worker.py "${args[@]}"
