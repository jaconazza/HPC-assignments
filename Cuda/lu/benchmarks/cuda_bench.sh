#!/usr/bin/env bash

# uso (da Cuda/lu): ./benchmarks/cuda_bench.sh <file.cu> [N1 N2 ...]
# e.g.: ./benchmarks/cuda_bench.sh lu_shared.cu
#       ./benchmarks/cuda_bench.sh lu_classic.cu 256 512 1024
#
# output: results_<file>.csv con colonne n,source,kernel,name,value
#   polybench -> exec_s: tempo polybench, run SENZA profiler
#   nvprof    -> total_ms, calls, avg_ms per ogni kernel
#   metrics   -> stalli (in % sul totale degli stalli), branch, dram:
#                misurati sul primo lancio di kernel_update

if [ $# -lt 1 ] || [ ! -f "$1" ]; then
    echo "Uso: $0 <file.cu> [N1 N2 ...]" >&2
    exit 1
fi

EXERCISE="$1"
shift
if [ $# -gt 0 ]; then SIZES=("$@"); else SIZES=(32 128 512 1024 2000 4000); fi

OUT="results_$(basename "${EXERCISE%.cu}").csv"
LOG=".nvprof_log.csv"

# stalli: nvprof li fornisce solo come % (non esiste un contatore assoluto)
METRICS="stall_sync,stall_memory_dependency,stall_exec_dependency,stall_memory_throttle,dram_read_transactions"
# branch divergence come conteggi assoluti (eventi), non come branch_efficiency %
EVENTS="branch,divergent_branch"

# make con la N corrente
mk() {
    make -s "EXERCISE=${EXERCISE}" "EXT_CFLAGS=-DN=${n} -DPOLYBENCH_TIME" "$@"
}

# esegue `make profile` con i flag nvprof dati e stampa righe "kernel,name,value"
prof() {
    rm -f "$LOG"
    mk profile "NVPROF_FLAGS=--csv --log-file ${LOG} $1" >/dev/null 2>&1
    python3 - "$LOG" <<'EOF'
import csv, sys
for r in csv.reader(open(sys.argv[1])):
    if len(r) != 8:
        continue
    if r[0] == "GPU activities":              # tempi per kernel
        k = r[7].split("(")[0]
        print(f"{k},total_ms,{r[2]}\n{k},calls,{r[3]}\n{k},avg_ms,{r[4]}")
    elif r[2].isdigit() and r[0] != "API calls":
        # metriche: Device,Kernel,Invocations,Metric,Descr,Min,Max,Avg
        # eventi:   Device,Kernel,Invocations,Event,Min,Max,Avg,Total
        print(f"{r[1].split('(')[0]},{r[3]},{r[7].rstrip('%')}")
EOF
}

# make profile usa sudo: password una volta, poi la tengo attiva
sudo -v || exit 1
while sleep 60; do sudo -n true; done 2>/dev/null &
KEEPALIVE=$!
trap 'kill $KEEPALIVE; rm -f "$LOG"' EXIT

echo "n,source,kernel,name,value" > "$OUT"
echo "[file] ${EXERCISE} -> ${OUT}"

for n in "${SIZES[@]}"; do
    echo "[N=${n}] build"
    mk clean all >/dev/null || { echo "build fallita" >&2; exit 1; }

    echo "[N=${n}] run"
    t=$(mk run 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | tail -n 1)
    echo "${n},polybench,,exec_s,${t}" >> "$OUT"

    echo "[N=${n}] nvprof"
    prof "--normalized-time-unit ms" | sed "s/^/${n},nvprof,/" >> "$OUT"

    # solo il primo lancio di kernel_update: profilarli tutti fa durare il replay ore
    echo "[N=${n}] metrics"
    prof "--kernels ::kernel_update:1 --metrics ${METRICS} --events ${EVENTS}" \
        | sed "s/^/${n},metrics,/" >> "$OUT"
done
