#!/usr/bin/env python3
"""The state of a pass over the mutants that spans several runs of `mutants.yml` (#107).

A pass tests every mutant once. Its state is four lists of mutant names, as `cargo mutants --list`
prints them: caught, unviable, missed and timeout. A run skips the first three. It tests the
timeouts again.

`cargo mutants --iterate` alone skips only the caught and the unviable ones. It would test every
missed mutant again each week; those are the slowest, and at the rate of the run of 2026-12-20 they
would soon take the whole run, so that a pass would never end.

    mutants_pass.py prepare --list FILE --previous DIR --state DIR --mutants-out DIR
    mutants_pass.py finish  --list FILE --state DIR --shards DIR --out DIR

`prepare` reads every result list under `--previous` (the state that an earlier run saved, or the
`mutants.out` directories of its shards), keeps the mutants that still exist, and writes the state
and the list that `--iterate` skips. `finish` adds the results of the shards, writes the new state
and prints a Markdown summary.
"""

import argparse
from pathlib import Path

KINDS = ("caught", "unviable", "missed", "timeout")
DONE = ("caught", "unviable", "missed")


def lines(path):
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x]


def load(root):
    """mutant -> kind, from every `<kind>.txt` under `root`."""
    found = {}
    # timeouts first: another result of the same mutant replaces a timeout
    for kind in reversed(KINDS):
        for path in sorted(Path(root).rglob(f"{kind}.txt")):
            found.update(dict.fromkeys(lines(path), kind))
    return found


def of_kind(state, *kinds):
    return sorted(m for m, kind in state.items() if kind in kinds)


def save(state, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        text = "".join(m + "\n" for m in of_kind(state, kind))
        (root / f"{kind}.txt").write_text(text, encoding="utf-8")


def prepare(args):
    listed = set(lines(Path(args.list)))
    # a mutant whose code moved or changed has another name: it is tested again
    state = {m: k for m, k in load(args.previous).items() if m in listed}
    save(state, args.state)
    out = Path(args.mutants_out)
    out.mkdir(parents=True, exist_ok=True)
    skip = of_kind(state, *DONE)
    (out / "previously_caught.txt").write_text(
        "".join(m + "\n" for m in skip), encoding="utf-8"
    )
    print(f"{len(listed)} mutants, {len(skip)} done in earlier runs of this pass")


def finish(args):
    listed = set(lines(Path(args.list)))
    before = load(args.state)
    run = {m: k for m, k in load(args.shards).items() if m in listed}
    state = {**before, **run}
    save(state, args.out)

    skipped = len(of_kind(before, *DONE))
    left = len(listed) - len(of_kind(state, *DONE))
    n = {kind: len(of_kind(run, kind)) for kind in KINDS}
    total = {kind: len(of_kind(state, kind)) for kind in KINDS}
    print("## Mutants: `colmat-base` to `colmat-core`\n")
    if left == 0:
        print("**The pass is complete.**\n")
    print("| | Mutants |\n|---|---:|")
    print(f"| All | {len(listed)} |")
    print(f"| Skipped, done in earlier runs of this pass | {skipped} |")
    print(f"| Tested in this run | {len(run)} |")
    print(f"| Left for later runs | {left} |")
    print("\n| | Caught | Missed | Unviable | Timeout (tested again) |")
    print("|---|---:|---:|---:|---:|")
    for name, c in (("This run", n), ("This pass", total)):
        print(
            f"| {name} | {c['caught']} | {c['missed']} | {c['unviable']} | {c['timeout']} |"
        )
    missed = of_kind(run, "missed")
    if missed:
        print("\n<details><summary>Missed in this run</summary>\n\n```text")
        print("\n".join(missed))
        print("```\n\n</details>")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for run, options in (
        (prepare, ("--list", "--previous", "--state", "--mutants-out")),
        (finish, ("--list", "--state", "--shards", "--out")),
    ):
        command = commands.add_parser(run.__name__)
        command.set_defaults(run=run)
        for option in options:
            command.add_argument(option, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
