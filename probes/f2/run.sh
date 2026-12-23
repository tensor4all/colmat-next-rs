#!/usr/bin/env bash
# F2 of the per-call fixed cost (#100, `README.md`). Counts the drivers' calls once (a build with
# `probe-counters`), then times this repository's primitives and drivers and the matching
# colmat-rs entries at tiny orders on one thread, in ABBA order (this repository, colmat-rs,
# colmat-rs, this repository; each record tagged with its `pass`), so that a disturbance during
# one pass shows as a spread. Writes every record (JSONL) to `$1` (default `f2.jsonl`), then
# prints the table (`table.sh`), the prediction (`predict.sh`) and the paired driver cells
# (`paired.sh`). Needs `jq`.
#
# Run it on an idle host, with nothing else measuring or building.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-f2.jsonl}
rev=$(git -C "$root" rev-parse HEAD)
theirs_rev=55bf149f2270cbb0434610b5b892678ae1d982ad
ours="$root/target/release/examples/f2_per_call"
theirs="$here/colmat-rs/target/release/f2-colmat-rs"
tag() { jq -c --argjson pass "$1" '. + {pass: $pass}'; }

# the counts, with the counters compiled in
(cd "$root" && cargo build --release -q -p colmat-core --example f2_per_call --features probe-counters)
F2_COUNTS=1 F2_REVISION=$rev "$ours" > "$out"
# the timed builds, without the counters; nothing is built after this point
(cd "$root" && cargo build --release -q -p colmat-core --example f2_per_call)
(cd "$here/colmat-rs" && cargo build --release -q --locked)
F2_REVISION=$rev "$ours" | tag 1 >> "$out"
F2_REVISION=$theirs_rev "$theirs" | tag 1 >> "$out"
F2_REVISION=$theirs_rev "$theirs" | tag 2 >> "$out"
F2_REVISION=$rev "$ours" | tag 2 >> "$out"
"$here/table.sh" "$out"
echo
"$here/predict.sh" "$out"
echo
"$here/paired.sh" "$out"
