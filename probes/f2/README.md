# F2: the per-call fixed cost

Class F2 of tensor4all-meta `docs/design/colmat-benchmark-probes.md` (tensor4all-meta#189), item 3
of #100, proposed in this trial: the time of one call of each primitive at tiny orders on one
thread, split into its parts, next to the matching colmat-rs entry, and the drivers' fixed cost
predicted from it (#100 item 4). F1, the counts, is the CI test
`crates/colmat-core/tests/probe_counts.rs`.

- `crates/colmat-core/examples/f2_per_call.rs`: this repository's primitives (`gemm`, `gemmt`,
  `trsm`, `swap_rows`, `lu_leaf`, `potrf_leaf`) on `NativeBackend` at the orders 1 to 32, each
  part timed (`plan`, `scratch`, `check`, `run`, `nested`, `entry`; `glue` derived); the LLT and
  LU drivers at 1 to 256: the entry and `*_in_place_with_plan` on a plan built once, their
  repetitions interleaved, and one plan build (#83 step 3 (c)); with `F2_COUNTS=1` and `--features probe-counters`, the
  drivers' counts instead. Its module documentation defines each part.
- `colmat-rs/`: colmat-rs's matching entries at the same orders, with the same operands and
  timing, at the revision of `parity/` (`55bf149f`), in its own workspace with its own
  `Cargo.lock`.
- `run.sh [out.jsonl]`: counts once, then times both in ABBA order (this repository, colmat-rs,
  colmat-rs, this repository), writes every record to `out.jsonl` and prints the three tables below.
- `table.sh out.jsonl`: per primitive, type and order, the parts, the entry, colmat-rs's entry
  and the ratio; `spread%` is the difference between the two passes of an entry.
- `predict.sh out.jsonl`: per driver, type and order, `fixed = Σ calls × per-call cost` (the
  counts times the parts at order 1), the driver's time, its gap to colmat-rs, and the two ratios.
- `paired.sh out.jsonl`: per driver, type and order, the entry, `with_plan` and colmat-rs's entry,
  the two ratios, and `saved`, the median of the paired differences `entry - with_plan`, with its
  spread between the passes.

```bash
probes/f2/run.sh f2.jsonl
```

Run it on an idle host, with nothing else measuring or building, and keep its output local
unless a pull request or issue asks for it. It needs `jq`. It is not in CI: timing needs a quiet
host. One run on the Apple M1 Pro takes about two minutes after the builds.

## Records

One JSON object per line, extending `colmat-tune/1` (design §4): `class` `"F"`, `probe` `"F2"`,
`library`, `revision`, `host` (architecture, OS, and for this repository the host class and the
instruction sets `colmat_base::host::info` reports; no host name), `primitive`, `dtype`, `m`, `n`,
`k`, `layout_class`, `width`, `part`, then the timing (`median_ns`, `q1_ns`, `q3_ns`, `min_ns`,
`rep_ns`: the time per call of each of 21 repetitions of about 2 ms; `samples`; `order`) or, for
`"part":"counts"`, the `counters` of one call; `run.sh` adds `pass`.

## Choices

- **Tiny orders on the native backend, not a no-op backend** (design §9, #100's open question).
  colmat-rs has no backend to swap, so only the real kernels give a per-call cost that can be set
  against colmat-rs's, which is what the gate of #83 asks. At order 1 the kernel is a single
  element, so the run is almost all dispatch and checks; the growth to order 32 shows the kernel.
  A no-op backend would isolate the glue exactly but compare with nothing.
- **Identities as operands**: the in-place calls (the solves, the leaves, the swaps) leave them
  as they are, or only permute their rows, so the repetitions never meet subnormals.
- **colmat-rs's matches**: `matmul`, `triangular::matmul` on the lower triangle, and
  `solve_lower_triangular_in_place` match `gemm`, `gemmt` and `trsm`. colmat-rs has no entry for a
  sequence of transpositions, so `swap_rows` is set against a loop of `swap_rows_idx` (one call per
  pair: not the same entry, so the ratio is indicative only), and no public LU or Cholesky leaf,
  so the leaves have no match and the drivers (`cholesky_in_place`, `lu_in_place`) are compared
  instead.
- **The prediction** uses the parts at order 1: it slightly overstates a run's fixed cost (a
  one-element kernel) and leaves out the driver's own glue between calls. colmat-rs's own fixed
  cost is not measured, so `fixed/gap` above 1 says only that this repository's fixed cost can
  account for the gap.
