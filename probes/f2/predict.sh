#!/usr/bin/env bash
# The prediction of an F2 run (`run.sh`, #100 item 4): for each driver, type and order, the fixed
# cost `Σ calls × per-call cost`, set against the driver's time and its gap to colmat-rs.
#
# The calls are the counts of one call (`"part":"counts"`, F1's counters); the per-call costs
# are the F2 parts at order 1, where the kernel does almost nothing: per primitive, a plan build
# costs its `plan`, a scratch query its `scratch`, a run its `run`; a stack check costs `check`.
# The run at order 1 still holds a one-element kernel, so the prediction slightly overstates the
# fixed cost of a run; the driver's own glue between calls is not in it, so it understates the
# whole. `fixed/gap` above 1 says the fixed cost alone can account for the gap to colmat-rs
# (which pays fixed costs of its own, not measured here). Needs `jq`.
set -euo pipefail
jq -rs '
  def mean: add / length;
  def r1: . * 10 | round / 10;
  def prims: ["gemm", "gemmt", "trsm", "potrf_leaf", "swap_rows", "lu_leaf"];
  def at1($lib; $prim; $dtype; $part):
    map(select(.library == $lib and .primitive == $prim and .dtype == $dtype and .n == 1
               and .part == $part) | .median_ns) | if length == 0 then null else mean end;
  def entry($lib; $prim; $dtype; $n):
    map(select(.library == $lib and .primitive == $prim and .dtype == $dtype and .n == $n
               and .part == "entry") | .median_ns) | if length == 0 then null else mean end;
  . as $all
  | ["driver", "dtype", "n", "plans", "queries", "runs", "fixed", "entry", "colmat-rs", "gap",
     "fixed/entry", "fixed/gap"],
    ($all[] | select(.part == "counts") | . as $c
      | ($c.dtype) as $d
      | ([prims[] as $p
          | ($c.counters.plans[$p] * ($all | at1("colmat-next-rs"; $p; $d; "plan") // 0))
            + ($c.counters.scratch_queries[$p] * ($all | at1("colmat-next-rs"; $p; $d; "scratch") // 0))
            + ($c.counters.runs[$p] * ($all | at1("colmat-next-rs"; $p; $d; "run") // 0))]
         | add)
        + $c.counters.stack_checks * ($all | at1("colmat-next-rs"; "gemm"; $d; "check") // 0)
      | . as $fixed
      | ($all | entry("colmat-next-rs"; $c.primitive; $d; $c.n)) as $ours
      | ($all | entry("colmat-rs"; $c.primitive; $d; $c.n)) as $theirs
      | (if $ours == null or $theirs == null then null else $ours - $theirs end) as $gap
      | [$c.primitive, $d, $c.n,
         ([$c.counters.plans[]] | add), ([$c.counters.scratch_queries[]] | add),
         ([$c.counters.runs[]] | add),
         ($fixed | r1),
         ($ours | if . == null then "-" else r1 end),
         ($theirs | if . == null then "-" else r1 end),
         ($gap | if . == null then "-" else r1 end),
         (if $ours == null then "-" else ($fixed / $ours * 100 | round / 100) end),
         (if $gap == null or $gap <= 0 then "-" else ($fixed / $gap * 100 | round / 100) end)]
      | map(tostring))
  | @tsv' "$1" | column -t -s $'\t'
