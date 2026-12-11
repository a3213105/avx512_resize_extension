#!/usr/bin/env python3
"""cpu_list_compact helper for find_optimal_config.sh.

"0 1 2 3" (space separated CPU ids) -> "0-3" style compact range list for
taskset. Kept out of the shell script: no inline Python in bash.

Usage:
    cpu_list_compact.py "0 1 2 3"        # -> 0-3
    cpu_list_compact.py "0 2 3 8"        # -> 0,2-3,8
"""
import sys


def compact(ids):
    ids = sorted(set(int(x) for x in ids))
    ranges, start, prev = [], None, None
    for i in ids:
        if start is None:
            start = prev = i
            continue
        if i == prev + 1:
            prev = i
            continue
        ranges.append((start, prev))
        start = prev = i
    if start is not None:
        ranges.append((start, prev))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(compact(sys.argv[1].split()))
