#!/usr/bin/env bash
#./benchmarks/cuda_bench.sh <file.cu>

EXERCISE="$1"
shift
if [ $# -gt 0 ]; then DATASETS=("$@"); else DATASETS=(MINI SMALL STANDARD LARGE EXTRALARGE); fi


KERNEL="kernel_update"
[ "$EXERCISE" = "lu_optimized.cu" ] && KERNEL="calculateSchurComplement"

METRICS="stall_sync,stall_memory_dependency,stall_exec_dependency,dram_read_transactions,shared_efficiency,shared_load_transactions_per_request"
EVENTS="branch,divergent_branch"

OUT="results_$(basename "${EXERCISE%.cu}").csv"
LOG=".nvprof_log.csv"


build() {
    make -s "EXERCISE=${EXERCISE}" "EXT_CFLAGS=-D$1_DATASET -DPOLYBENCH_TIME" clean all >/dev/null
}

prof() {
    rm -f "$LOG"
    make -s "EXERCISE=${EXERCISE}" "NVPROF_FLAGS=--csv --log-file ${LOG} $1" profile >/dev/null 2>&1
    python3 - "$LOG" <<'EOF'
import csv, sys
for r in csv.reader(open(sys.argv[1])):
    if len(r) != 8:
        continue
    if r[0] == "GPU activities":                  # tempi per kernel
        k = r[7].split("(")[0]
        print(f"{k},total_ms,{r[2]}\n{k},calls,{r[3]}\n{k},avg_ms,{r[4]}")
    elif r[2].isdigit() and r[0] != "API calls":  # metriche ed eventi
        print(f"{r[1].split('(')[0]},{r[3]},{r[7].rstrip('%')}")
EOF
}

sudo -v || exit 1
trap 'rm -f "$LOG"' EXIT
echo "dataset,source,kernel,name,value" > "$OUT"


for d in "${DATASETS[@]}"; do
    echo "[tempi]   ${d}"
    build "$d" || exit 1
    t=$(./lu_acc 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | tail -n 1)
    echo "${d},polybench,,exec_s,${t}" >> "$OUT"
    prof "--normalized-time-unit ms" | sed "s/^/${d},nvprof,/" >> "$OUT"
done

for d in "${DATASETS[@]}"; do
    echo "[metrics] ${d}"
    build "$d" || exit 1
    prof "--kernels ::${KERNEL}:1 --metrics ${METRICS} --events ${EVENTS}" | sed "s/^/${d},metrics,/" >> "$OUT"
done

echo "risultati in ${OUT}"
