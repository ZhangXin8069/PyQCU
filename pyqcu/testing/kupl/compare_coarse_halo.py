#!/usr/bin/env python3
"""Compare KUPL coarse-halo face dumps across ranks.

The C++ side (KUPL_COARSE_HALO_DUMP=<path>) writes one <path>.rankN file per
rank with, for every distributed direction: face_sites, E, the packed send
face and the received face (E*face_sites complexes each).

For the exchange to be correct, rank A's send[d] must equal the recv[d^1] of
its peer.  Without rank coordinates in the dump we test every (rank, rank,
direction) combination and report the best match per direction; a peer pair
with ~0 difference means the exchange itself is right, a large difference
with a matching multiset means the face ordering differs.
"""
import sys
from collections import defaultdict


def parse(path):
    ranks = {}
    with open(path) as handle:
        rank = None
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "dir":
                direction = int(parts[1])
                face_sites = int(parts[3])
                e = int(parts[5])
                entry = {"sites": face_sites, "E": e, "s": [], "r": []}
                ranks.setdefault(direction, []).append(entry)
                current = entry
            elif parts[0] == "s":
                current["s"].append(complex(float(parts[2]), float(parts[3])))
            elif parts[0] == "r":
                current["r"].append(complex(float(parts[2]), float(parts[3])))
    return ranks


def main():
    files = sys.argv[1:]
    dumps = {}
    for path in files:
        rank = path.rsplit(".rank", 1)[1]
        dumps[int(rank)] = parse(path)
    ranks = sorted(dumps)
    print("ranks:", ranks)
    first = dumps[ranks[0]]
    for direction in sorted(first):
        entry = first[direction][0]
        print(f"direction {direction}: sites={entry['sites']} E={entry['E']}")
    worst = 0.0
    for direction in sorted(first):
        best = None
        for a in ranks:
            for b in ranks:
                if a == b:
                    continue
                sa = dumps[a][direction][0]["s"]
                rb = dumps[b][direction ^ 1][0]["r"]
                if len(sa) != len(rb):
                    continue
                diff = max(abs(x - y) for x, y in zip(sa, rb))
                if best is None or diff < best[0]:
                    best = (diff, a, b)
        if best is None:
            print(f"direction {direction}: no pair with matching sizes")
            continue
        diff, a, b = best
        worst = max(worst, diff)
        print(f"direction {direction}: best send(r{a}) vs recv(r{b}, dir^1) "
              f"maxabs={diff:.3e}")
    print(f"worst best-match difference: {worst:.3e}")


if __name__ == "__main__":
    main()
