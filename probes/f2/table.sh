#!/usr/bin/env bash
# The table of an F2 run (`run.sh`): per primitive, type and order, this repository's parts and
# entry, colmat-rs's entry, and their ratio. Each time is the mean of the passes' medians;
# `spread` is the largest difference between two passes of an entry, in percent of its mean.
# Needs `jq`.
set -euo pipefail
jq -rs '
  def order: [.primitive, .dtype, .n];
  def key: "\(.primitive) \(.dtype) \(.n)";
  def r1: . * 10 | round / 10;
  def mean: add / length;
  def spread: if length < 2 or mean == 0 then null else (max - min) / mean * 100 | r1 end;
  def cell: if . == null then "-" else tostring end;
  map(select(.part != "counts"))
  | (map(select(.library == "colmat-next-rs")) | sort_by(order) | group_by(order)
      | map({key: (.[0] | key),
             parts: (group_by(.part) | map({(.[0].part): (map(.median_ns) | mean)}) | add),
             spread: (map(select(.part == "entry") | .median_ns) | spread)})) as $ours
  | (map(select(.library == "colmat-rs")) | group_by(key)
      | map({((.[0]) | key): {t: (map(.median_ns) | mean), spread: (map(.median_ns) | spread)}})
      | add // {}) as $theirs
  | ["primitive", "dtype", "n", "plan", "scratch", "check", "run", "nested", "glue", "entry",
     "spread%", "colmat-rs", "spread%", "ratio"],
    ($ours[] | .key as $k | ($k | split(" ")) as $f | .parts as $p | ($theirs[$k]) as $t
      | [$f[0], $f[1], $f[2]]
        + ([$p.plan, $p.scratch, $p.check, $p.run, $p.nested, $p.glue, $p.entry]
           | map(if . == null then null else r1 end | cell))
        + [(.spread | cell), ($t.t | if . == null then null else r1 end | cell),
           ($t.spread | cell),
           (if $t == null or $t.t == 0 or $p.entry == null then "-"
            else ($p.entry / $t.t * 100 | round / 100 | tostring) end)])
  | @tsv' "$1" | column -t -s $'\t'
