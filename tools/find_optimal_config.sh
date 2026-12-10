#!/bin/bash
# Find the optimal AVX-512 resize configuration for all four kernels
# (bilinear_u8 / bicubic_u8 / bilinear_f32 / bicubic_f32).
#
# The OpenMP pool is fixed by OMP_NUM_THREADS at process start, and each
# subprocess is pinned to a group of CPUs. For every requested thread count
# the usable CPUs are divided into groups of that size and the test cases are
# round-robin sharded across the groups, so all groups of one thread count run
# IN PARALLEL as separate instances, each covering a disjoint subset of cases.
# All instances append rows into the same cumulative CSV; at the end a single
# aggregate summary is regenerated from the full CSV.
#
# Usable CPUs come from (mutually exclusive):
#   --cpu-list "0-63,128-191" : explicit Linux cpu ids
#   --numa "0,1"              : NUMA node ids, expanded to their CPUs
#   (default)                 : all online CPUs
#
# Usage:
#   ./tools/find_optimal_config.sh                          # all cases, threads 1 and 8
#   ./tools/find_optimal_config.sh --quick                  # small representative subset
#   ./tools/find_optimal_config.sh --threads "1 4 8"        # custom thread counts
#   ./tools/find_optimal_config.sh --iters 30 --warmup 5
#   ./tools/find_optimal_config.sh --cpu-list "0-15,64-79" --threads 8
#   ./tools/find_optimal_config.sh --numa 0,1 --threads 4
#   ./tools/find_optimal_config.sh --profile load --threads 8 --cpu-list "0-31"

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON_CMD=${PYTHON_CMD:-$(command -v python3 || command -v python)}
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of the tree

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

die() { echo -e "${RED}Error: $*${NC}" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
THREADS="1 8"
MODES="bilinear_u8 bicubic_u8 bilinear_f32 bicubic_f32"
QUICK=false
ITERS=""
WARMUP=""
PROFILES=()          # repeatable --profile NAME
CPU_LIST=""          # explicit cpu ids, e.g. "0-63,128-191"
NUMA_NODES=""        # numa node ids, e.g. "0,1" (pinned with numactl)
JOBS=""              # cap on parallel instances (default = number of groups)

usage() {
    cat <<EOF
Usage: $0 [--quick] [--threads '1 4 8'] [--modes 'k1 k2 ...']
          [--profile NAME]... [--iters N] [--warmup N]
          [--cpu-list LIST | --numa LIST] [--jobs N]

Case selection:
  --quick          small representative subset of cases
  --profile NAME   restrict to a named micro-arch profile from
                   scripts/bench_cases.py (load/gather/compute; repeatable)

CPU binding / parallelism:
  --cpu-list LIST  usable Linux cpu ids, e.g. "0-15,64-79" (default: online)
  --numa LIST      usable NUMA node ids, e.g. "0,1" (numactl pinning)
  --threads '...'  per-instance OMP thread counts; the usable CPUs are split
                   into groups of this size -> one parallel instance per group
  --jobs N         cap on parallel instances (default: one per CPU group)

Timing:
  --iters N        timed iterations per measurement (default 20)
  --warmup N       warmup iterations (default 5)
EOF
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick) QUICK=true; shift ;;
        --profile) PROFILES+=(--profile "$2"); shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --modes) MODES="$2"; shift 2 ;;
        --iters) ITERS="$2"; shift 2 ;;
        --warmup) WARMUP="$2"; shift 2 ;;
        --cpu-list) CPU_LIST="$2"; shift 2 ;;
        --numa) NUMA_NODES="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

[[ -n "$CPU_LIST" && -n "$NUMA_NODES" ]] && die "--cpu-list and --numa are mutually exclusive"

# ---------------------------------------------------------------------------
# Prerequisites
# ---------------------------------------------------------------------------
if ! $PYTHON_CMD -c "import torch" 2>/dev/null; then
    die "PyTorch not found"
fi
if ! $PYTHON_CMD -c "import avx512_resize_extension as avx" 2>/dev/null; then
    die "AVX-512 extension not found (build it first)"
fi

# ---------------------------------------------------------------------------
# CPU list handling
# ---------------------------------------------------------------------------
expand_cpus() {   # "0-3,8,10-11" -> sorted unique ids, one per line
    echo "$1" | tr ',' '\n' | while read -r part; do
        [[ -z "$part" ]] && continue
        if [[ "$part" == *-* ]]; then
            seq "${part%-*}" "${part#*-}"
        else
            echo "$part"
        fi
    done | sort -n | uniq
}

if [[ -n "$NUMA_NODES" ]]; then
    if ! command -v numactl >/dev/null 2>&1; then
        die "--numa requires numactl"
    fi
    CPU_IDS=""
    for node in ${NUMA_NODES//,/ }; do
        node_cpus=$(numactl --cpunodebind="$node" --show 2>/dev/null \
            | awk '/^cpubind:/{found=1; next} found{print; exit}' \
            | tr -d ' ')
        [[ -z "$node_cpus" ]] && die "cannot resolve CPUs of NUMA node $node"
        # cpubind line may be a range list like 0-63,128-191 -> normalize
        CPU_IDS="${CPU_IDS:+$CPU_IDS
}$(expand_cpus "$node_cpus")"
    done
    CPU_IDS=$(echo "$CPU_IDS" | sort -n | uniq | tr '\n' ' ')
elif [[ -n "$CPU_LIST" ]]; then
    CPU_IDS=$(expand_cpus "$CPU_LIST" | tr '\n' ' ')
    # Group the explicit CPUs by NUMA node before slicing them into
    # per-instance chunks, so each chunk stays inside one node (avoids
    # groups whose threads straddle the UPI link). Requires lscpu.
    if command -v lscpu >/dev/null 2>&1; then
        noded_ids=$(lscpu -p=CPU,NODE 2>/dev/null | grep -v '^#' \
            | awk -F, -v list=",$(expand_cpus "$CPU_LIST" | tr '\n' ',')" \
                'index(list, "," $1 ",") {printf "%s node%s\n", $1, $2}' \
            | sort -k2,2 -k1,1n | awk '{printf "%s%s", sep, $1; sep=" "}')
        [[ -n "$noded_ids" ]] && CPU_IDS="$noded_ids" && \
            echo -e "${BLUE}NUMA-aware order: ${CPU_IDS}${NC}"
    fi
else
    CPU_IDS=$(lscpu -p=CPU 2>/dev/null | grep -v '^#' | sort -n | uniq | tr '\n' ' ')
    [[ -z "${CPU_IDS// }" ]] && CPU_IDS="$(seq 0 $(( $(nproc) - 1 )) )"
fi
CPU_IDS="${CPU_IDS# }"; CPU_IDS="${CPU_IDS% }"
[[ -z "$CPU_IDS" ]] && die "no usable CPUs"
N_CPUS=$(echo "$CPU_IDS" | wc -w)

# Only bind with numactl in the --numa mode; otherwise pin per-group with
# taskset to the exact group cpus.
PIN_WITH_NUMACTL=false
[[ -n "$NUMA_NODES" ]] && PIN_WITH_NUMACTL=true

# ---------------------------------------------------------------------------
# Results directory: one timestamped run directory per invocation under results/
# ---------------------------------------------------------------------------
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="$PROJECT_ROOT/results/optimal_config_${RUN_STAMP}"
mkdir -p "$RESULTS_DIR"
CSV_OUT="$RESULTS_DIR/optimal_all.csv"
SUMMARY_OUT="$RESULTS_DIR/optimal_all_summary.txt"
LOG_DIR="$RESULTS_DIR/logs"
mkdir -p "$LOG_DIR"

echo "========================================"
echo "AVX-512 Resize (u8 + f32) Optimization Search"
echo "========================================"
echo ""
echo -e "${BLUE}Thread counts : ${THREADS}${NC}"
echo -e "${BLUE}Modes         : ${MODES}${NC}"
echo -e "${BLUE}Mode          : $( [ "$QUICK" = true ] && echo quick || echo all ) cases${NC}"
[[ ${#PROFILES[@]} -gt 0 ]] && echo -e "${BLUE}Profiles      : ${PROFILES[*]#--profile }${NC}"
echo -e "${BLUE}Usable CPUs   : ${N_CPUS}  [${CPU_IDS}]${NC}"
[[ -n "$JOBS" ]] && echo -e "${BLUE}Max parallel  : ${JOBS}${NC}"
echo ""

# ---------------------------------------------------------------------------
# Extra args passed to every worker instance.
# Each worker appends to its OWN private CSV (P0: parallel appends into a
# single shared file can interleave mid-line and corrupt rows); the parent
# merges the per-worker files into the run CSV after each wave.
PY_ARGS=(--summary-out "$SUMMARY_OUT" --modes $MODES)
[[ ${#PROFILES[@]} -gt 0 ]] && PY_ARGS+=("${PROFILES[@]}")
[[ "$QUICK" = true && ${#PROFILES[@]} -eq 0 ]] && PY_ARGS+=(--quick)
[[ -n "$ITERS" ]] && PY_ARGS+=(--iters "$ITERS")
[[ -n "$WARMUP" ]] && PY_ARGS+=(--warmup "$WARMUP")

# "0 1 2 3" -> "0-3" style cpu list for taskset (helper in cpu_list_compact.py)
cpu_list_compact() {
    "$PYTHON_CMD" "$SCRIPT_DIR/cpu_list_compact.py" "$1"
}

run_group() {
    # $1=threads  $2=group cpus (space separated)  $3=shard index  $4=shard count
    local t="$1" gcpus="$2" sidx="$3" scount="$4"
    local tag="t${t}_g${sidx}"
    local worker_csv="$LOG_DIR/${tag}.csv"   # private: no cross-worker appends
    # A stale worker CSV from a previous killed attempt would be appended to
    # by this worker (python opens 'a') and duplicated at merge time.
    rm -f "$worker_csv"
    local pin=()
    if $PIN_WITH_NUMACTL; then
        pin=(numactl --cpunodebind="$NUMA_NODES" --membind="$NUMA_NODES")
    elif command -v taskset >/dev/null 2>&1; then
        pin=(taskset -c "$(cpu_list_compact "$gcpus")")
    fi
    echo -e "${YELLOW}  [${tag}] threads=${t} cpus=[$(echo $gcpus | tr ' ' ',')] cases ${sidx}/${scount}${NC}"
    OMP_NUM_THREADS="$t" "${pin[@]}" $PYTHON_CMD "$SCRIPT_DIR/find_optimal_config.py" \
        --results-dir "$RESULTS_DIR" --threads "$t" \
        --shard-count "$scount" --shard-index "$sidx" \
        --csv-out "$worker_csv" --no-header \
        "${PY_ARGS[@]}" \
        > "$LOG_DIR/${tag}.log" 2>&1 &
}

# ---------------------------------------------------------------------------
# Launch: for every thread count, split cases across parallel CPU groups.
# ---------------------------------------------------------------------------
for t in $THREADS; do
    [[ "$t" -lt 1 ]] && die "thread count must be >= 1"
    [[ -n "$ITERS" && "$ITERS" -lt 1 ]] && die "--iters must be >= 1"
    [[ -n "$WARMUP" && "$WARMUP" -lt 0 ]] && die "--warmup must be >= 0"
    [[ -n "$JOBS" && "$JOBS" -lt 1 ]] && die "--jobs must be >= 1"

    # Number of (case, mode) work units for this thread count (bounds the
    # useful shard count; the python side packs units LPT-style per shard).
    n_cases=$($PYTHON_CMD "$SCRIPT_DIR/find_optimal_config.py" \
        --threads "$t" --modes $MODES \
        --list-shard-count ${PROFILES[@]+"${PROFILES[@]}"} \
        $([[ "$QUICK" = true && ${#PROFILES[@]} -eq 0 ]] && echo --quick))
    [[ -z "$n_cases" ]] && die "cannot determine unit count for threads=$t"

    n_groups=$(( N_CPUS / t ))
    [[ "$n_groups" -lt 1 ]] && die "not enough usable CPUs (${N_CPUS}) for a ${t}-thread group"
    [[ "$n_groups" -gt "$n_cases" ]] && n_groups=$n_cases
    [[ -n "$JOBS" && "$n_groups" -gt "$JOBS" ]] && n_groups=$JOBS

    echo -e "${YELLOW}=== threads=${t} : ${n_groups} parallel group(s) x ${t} cpus, ${n_cases} (case,mode) units LPT-sharded ===${NC}"

    # Consecutive chunks of t cpus: group g gets cpus [g*t, (g+1)*t).
    read -ra IDArr <<< "$CPU_IDS"
    pids=()
    for (( g=0; g<n_groups; g++ )); do
        gcpus="${IDArr[g*t]}"
        for (( c=1; c<t; c++ )); do
            gcpus="$gcpus ${IDArr[g*t+c]}"
        done
        run_group "$t" "$gcpus" "$g" "$n_groups"
        pids+=($!)
    done

    # Wait for this thread count's wave and report failures.
    fail=0
    for pid in "${pids[@]}"; do
        wait "$pid" || fail=$((fail+1))
    done
    [[ "$fail" -gt 0 ]] && die "$fail instance(s) failed for threads=$t (see $LOG_DIR)"

    # Merge into the run CSV (single sequential writer). The existing CSV
    # (previous waves) MUST be carried over: replacing it with only this
    # wave's rows would silently drop every earlier thread count (P0).
    local merge_fail=0
    : > "$CSV_OUT.tmp"
    if [[ -s "$CSV_OUT" ]]; then
        cat "$CSV_OUT" >> "$CSV_OUT.tmp"   # keep previous waves (incl. header)
    else
        printf '%s\n' "test_case,mode,layout,option_name,option_value,threads,avg_ms,p95_ms,torch_ref_ms,speedup_vs_torch,source" \
            > "$CSV_OUT.tmp"
    fi
    for (( g=0; g<n_groups; g++ )); do
        wc="$LOG_DIR/t${t}_g${g}.csv"
        if [[ ! -s "$wc" ]]; then
            echo -e "${RED}  WARNING: empty worker CSV $wc${NC}"
            merge_fail=1
            continue
        fi
        cat "$wc" >> "$CSV_OUT.tmp"
    done
    [[ "$merge_fail" -gt 0 ]] && die "missing worker CSV(s) for threads=$t"
    mv "$CSV_OUT.tmp" "$CSV_OUT"
    rows=$(( $(wc -l < "$CSV_OUT") ))
    echo -e "${GREEN}  all ${n_groups} group(s) done for threads=${t} (${rows} CSV lines)${NC}"
    echo ""
done

# ---------------------------------------------------------------------------
# Final combined summary from the cumulative CSV (single process, all rows)
# ---------------------------------------------------------------------------
echo -e "${YELLOW}=== Aggregating results into a combined summary ===${NC}"
$PYTHON_CMD "$SCRIPT_DIR/find_optimal_config.py" \
    --csv-out "$CSV_OUT" --summary-out "$SUMMARY_OUT" --summarize-only

echo ""
echo -e "${GREEN}========================================"
echo "Optimization search completed!"
echo "========================================${NC}"
echo "  CSV     : $CSV_OUT"
echo "  Summary : $SUMMARY_OUT"
echo "  Logs    : $LOG_DIR/"
