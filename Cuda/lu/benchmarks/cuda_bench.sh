#!/usr/bin/env bash

# use (da Cuda/lu): ./benchmarks/cuda_bench.sh <file.cu> [N1 N2 ...]
# e.g.: ./benchmarks/cuda_bench.sh lu_shared.cu
#       ./benchmarks/cuda_bench.sh lu_classic.cu 256 512 1024

if [ $# -lt 1 ]; then
    echo "Uso: $0 <file.cu> [N1 N2 ...]" >&2
    exit 1
fi

EXERCISE="$1"
shift

if [ ! -f "$EXERCISE" ]; then
    echo "File non trovato: $EXERCISE" >&2
    exit 1
fi

EXTRA_FLAGS="-DPOLYBENCH_TIME"
BUILD_FLAGS=""

if [ $# -gt 0 ]; then
    SIZES=("$@")
else
    SIZES=(32 128 512 1024 2000 4000)
fi

OUT_CSV="results_$(basename "${EXERCISE%.cu}").csv"

HEADER="exec_time_s,tool,n,rep,wall_seconds,kernel,calls,total_ms,avg_ms,min_ms,max_ms,exit_status"

reps_for() {
    if [ "$1" -ge 2000 ]; then echo 3; else echo 5; fi
}

write_row() {
    local IFS=,
    echo "$*" >> "$OUT_CSV"
}

elapsed() {
    awk -v s="$1" -v e="$2" 'BEGIN { printf "%.3f", e - s }'
}

build() {
    local n="$1"
    BUILD_FLAGS="-DN=${n} ${EXTRA_FLAGS}"
    local out
    if ! out=$(make "EXERCISE=${EXERCISE}" "EXT_CFLAGS=${BUILD_FLAGS}" clean all 2>&1); then
        echo "$out"
        echo "build failed" >&2
        exit 1
    fi
}

polybench_time() {
    grep -oE '[0-9]+\.[0-9]+' <<< "$1" | tail -n 1
}


parse_nvprof() {
    python3 - "$1" <<'EOF'
import csv, sys
with open(sys.argv[1]) as f:
    for r in csv.reader(f):
        if len(r) < 8 or r[0] != "GPU activities":
            continue
        name = r[7].split("(")[0].strip()
        print(",".join([name, r[3], r[2], r[4], r[5], r[6]]))
EOF
}

run_nvprof() {
    local log start end
    log=$(mktemp)
    start=$(date +%s.%N)
    
    NV_STDOUT=$(make -s "EXERCISE=${EXERCISE}" "EXT_CFLAGS=${BUILD_FLAGS}" \
        "NVPROF_FLAGS=--csv --normalized-time-unit ms --log-file ${log}" profile 2>/dev/null)
    NV_RC=$?
    end=$(date +%s.%N)
    NV_WALL=$(elapsed "$start" "$end")
    NV_TIME=$(polybench_time "$NV_STDOUT")
    NV_KERNELS=$(parse_nvprof "$log")
    rm -f "$log"
}

# run separata: con le metriche nvprof riesegue i kernel e falsa i tempi
METRICS="stall_sync,stall_memory_dependency,inst_executed,dram_read_transactions"

run_metrics() {
    make -s "EXERCISE=${EXERCISE}" "EXT_CFLAGS=${BUILD_FLAGS}" \
        "NVPROF_FLAGS=--csv --kernels kernel_update --metrics ${METRICS} --log-file metrics_$(basename "${EXERCISE%.cu}")_N$1.csv" \
        profile >/dev/null 2>&1
}

main() {
   
    sudo -v || exit 1

    echo "$HEADER" > "$OUT_CSV"
    echo "[file] ${EXERCISE} -> ${OUT_CSV}"

    local n rep reps line
    for n in "${SIZES[@]}"; do
        echo "[build] N=${n}"
        build "$n"

        reps=$(reps_for "$n")
        for ((rep = 1; rep <= reps; rep++)); do
            echo "  [nvprof] rep ${rep}/${reps}"
            run_nvprof
            if [ -z "$NV_KERNELS" ]; then
                write_row "$NV_TIME" nvprof "$n" "$rep" "$NV_WALL" "" "" "" "" "" "" "$NV_RC"
                continue
            fi
            while IFS= read -r line; do
                write_row "$NV_TIME" nvprof "$n" "$rep" "$NV_WALL" "$line" "$NV_RC"
            done <<< "$NV_KERNELS"
        done

        echo "  [metrics]"
        run_metrics "$n"
    done
}

main "$@"