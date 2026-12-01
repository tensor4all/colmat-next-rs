#!/usr/bin/env bash
# The LLT parity check (#75): this repository's Cholesky driver and colmat-rs's must give the same
# bits. Builds and runs both sides (`README.md`), then compares their lines.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
ours=$(cd "$root" && cargo run --release -q -p colmat-core --example llt_parity)
theirs=$(cd "$here/colmat-rs" && cargo run --release -q --locked)
echo "this repository:"
echo "$ours"
if [ "$ours" != "$theirs" ]; then
  echo "colmat-rs:"
  echo "$theirs"
  echo "::error::the LLT factor's bits differ from colmat-rs's"
  diff <(echo "$ours") <(echo "$theirs") || true
  exit 1
fi
echo "the same bits as colmat-rs in every case"
