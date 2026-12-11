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

# Resolve allowed CPU IDs, then partition by NUMA node. Never split a worker
# across nodes. A node with fewer than t allowed CPUs contributes no t-worker.
ALLOWED_CPUS=$("$PYTHON_CMD" -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))')
[[ -n "$ALLOWED_CPUS" ]] || die "empty process affinity"
[[ -z "$NUMA_NODES" ]] || command -v numactl >/dev/null || die "--numa requires numactl"
NODE_CPU_GROUPS=()
if [[ -n "$NUMA_NODES" ]]; then
    REQUESTED_NODES="${NUMA_NODES//,/ }"
else
    REQUESTED_NODES=$(find /sys/devices/system/node -maxdepth 1 -type d -name 'node[0-9]*' -printf '%f ' 2>/dev/null | sed 's/node//g')
    [[ -n "$REQUESTED_NODES" ]] || REQUESTED_NODES=0
fi
CPU_IDS=""
for node in $REQUESTED_NODES; do
    [[ "$node" =~ ^[0-9]+$ ]] || die "invalid NUMA node $node"
    node_file="/sys/devices/system/node/node${node}/cpulist"
    if [[ -r "$node_file" ]]; then
        raw=$(expand_cpus "$(cat "$node_file")")
    else
        [[ "$node" == 0 ]] || die "missing $node_file"
        raw=$(printf '%s\n' $ALLOWED_CPUS)
    fi
    selected=""
    for cpu in $raw; do
        [[ " $ALLOWED_CPUS " == *" $cpu "* ]] || continue
        if [[ -n "$CPU_LIST" ]]; then
            [[ " $(expand_cpus "$CPU_LIST" | tr '\n' ' ') " == *" $cpu "* ]] || continue
        fi
        selected="$selected $cpu"
    done
    selected="${selected# }"
    if [[ -n "$selected" ]]; then
        NODE_CPU_GROUPS+=("$node:$selected")
        CPU_IDS="$CPU_IDS $selected"
    fi
done
CPU_IDS="${CPU_IDS# }"
[[ -n "$CPU_IDS" ]] || die "no allowed CPUs in selected NUMA nodes"
N_CPUS=$(wc -w <<< "$CPU_IDS")
command -v taskset >/dev/null || die "taskset is required"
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
printf '%s\n' 'test_case,mode,layout,option_name,option_value,threads,avg_ms,p95_ms,torch_ref_ms,speedup_vs_torch,source' > "$CSV_OUT"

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
PY_ARGS=(--modes $MODES)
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
    local node="$5"
    local pin=(taskset -c "$(cpu_list_compact "$gcpus")")
    if [[ -n "$NUMA_NODES" ]]; then
        # Fail explicitly before launching a background worker when memory
        # binding is unavailable (e.g. restricted containers / mempolicy).
        local probe_log="$LOG_DIR/${tag}.numa_probe.log"
        if ! numactl --membind="$node" "${pin[@]}" /bin/true >"$probe_log" 2>&1; then
            die "NUMA memory binding failed for node $node, worker $tag: $(cat "$probe_log"). Check mempolicy permissions and node availability."
        fi
        pin=(numactl --membind="$node" "${pin[@]}")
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

    group_cpus=() group_nodes=()
    for spec in "${NODE_CPU_GROUPS[@]}"; do
        node="${spec%%:*}"
        cpus="${spec#*:}"
        read -ra ids <<< "$cpus"
        for ((off=0; off+t<=${#ids[@]}; off+=t)); do
            chunk="${ids[off]}"
            for ((c=1;c<t;c++)); do chunk="$chunk ${ids[off+c]}"; done
            group_cpus+=("$chunk")
            group_nodes+=("$node")
        done
    done
    n_groups=${#group_cpus[@]}
    (( n_groups > 0 )) || die "no single NUMA node has $t usable CPUs"
    (( n_groups > n_cases )) && n_groups=$n_cases
    [[ -n "$JOBS" && "$n_groups" -gt "$JOBS" ]] && n_groups=$JOBS
    echo "=== threads=$t: $n_groups NUMA-local worker(s) ==="
    pids=()
    for ((g=0;g<n_groups;g++)); do
        run_group "$t" "${group_cpus[g]}" "$g" "$n_groups" "${group_nodes[g]}"
        pids+=($!)
    done
    # Wait for this thread count's wave and report failures.
    fail=0
    for pid in "${pids[@]}"; do
        wait "$pid" || fail=$((fail+1))
    done
    [[ "$fail" -gt 0 ]] && die "$fail instance(s) failed for threads=$t (see $LOG_DIR)"

    # Merge the wave's private worker CSVs into the run CSV (single writer,
    # sequentially — cannot interleave). Header arrives from the first file.
    merge_fail=0
    for (( g=0; g<n_groups; g++ )); do
        wc="$LOG_DIR/t${t}_g${g}.csv"
        if [[ ! -s "$wc" ]]; then
            echo -e "${RED}  WARNING: empty worker CSV $wc${NC}"
            merge_fail=1
            continue
        fi
        cat "$wc" >> "$CSV_OUT"
    done
    [[ "$merge_fail" -gt 0 ]] && die "missing worker CSV(s) for threads=$t"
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
