#!/usr/bin/env bash
# The paired driver cells of an F2 run (`run.sh`, #83 step 3 (c)): per driver, type and order, the
# entry (which builds the plan), `*_in_place_with_plan` on a plan built once, colmat-rs's entry,
# and the two ratios to it. `saved` is `entry` less `with_plan`, the median of the paired
# differences of a pass; `plan` is one plan build. Each time is the mean of the passes' medians,
# in ns; `+-` is the largest difference between two passes of `saved`. The entry
# builds one plan more, so `saved` should be near `plan`; where it is not, or where `+-` is as
# large, the pair does not resolve the difference. Needs `jq`.
set -euo pipefail
jq -rs '
  def r1: . * 10 | round / 10;
  def r2: . * 100 | round / 100;
  def cell(f): if . == null then "-" else f | tostring end;
  def medians($lib; $part): map(select(.library == $lib and .part == $part) | .median_ns);
  def mean: if length == 0 then null else add / length end;
  def over($t): if . == null or $t == null or $t == 0 then null else . / $t end;
  map(select((.primitive == "llt" or .primitive == "lu") and .part != "counts"))
  | sort_by([.primitive, .dtype, .n]) | group_by([.primitive, .dtype, .n])
  | ["driver", "dtype", "n", "entry", "with_plan", "colmat-rs", "entry/rs", "with_plan/rs",
     "saved", "+-", "plan", "saved/entry"],
    (.[] | .[0] as $k
      | (medians("colmat-next-rs"; "saved")) as $s
      | (medians("colmat-next-rs"; "entry") | mean) as $e
      | (medians("colmat-next-rs"; "with_plan") | mean) as $w
      | (medians("colmat-next-rs"; "plan") | mean) as $p
      | (medians("colmat-rs"; "entry") | mean) as $t
      | [$k.primitive, $k.dtype, ($k.n | tostring),
         ($e | cell(r1)), ($w | cell(r1)), ($t | cell(r1)),
         ($e | over($t) | cell(r2)), ($w | over($t) | cell(r2)),
         ($s | mean | cell(r1)),
         (if ($s | length) < 2 then "-" else ($s | max - min | r1 | tostring) end),
         ($p | cell(r1)),
         ($s | mean | over($e) | cell(. * 100 | r1 | tostring + "%"))])
  | @tsv' "$1" | column -t -s $'\t'
