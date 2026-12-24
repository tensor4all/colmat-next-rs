#!/usr/bin/env python3
"""The state of a pass over the mutants that spans several runs of `mutants.yml` (#107).

A pass tests every mutant once. Its state is four lists of mutant names, as `cargo mutants --list`
prints them: caught, unviable, missed and timeout. A run skips them all, except the timeouts under
a shorter limit than the present one: those are tested again. A mutant that hangs times out under
any limit, so a timeout under the present limit is a result like the others.

`cargo mutants --iterate` alone skips only the caught and the unviable ones. It would test every
missed mutant again each week; those are the slowest, and at the rate of the run of 2026-12-20 they
would soon take the whole run, so that a pass would never end.

    mutants_pass.py prepare --list FILE --previous DIR --timeout S --state DIR --mutants-out DIR
    mutants_pass.py run     --minutes N -- COMMAND...
    mutants_pass.py finish  --list FILE --state DIR --timeout S --shards DIR --out DIR

`prepare` reads every result list under `--previous` (the state that an earlier run saved, or the
`mutants.out` directories of its shards), keeps the mutants that still exist, and writes the state
and the list that `--iterate` skips. The results that match no mutant any more go to `stale.txt`: a
name contains the line number, so an edit above a mutant gives it a new name, and it is tested again.
`run` runs a shard, interrupts it after the given time as Ctrl-C would, and then exits with 124;
otherwise with the exit code of the command. `finish` adds the results of the shards, writes the new
state and prints a Markdown summary.

The state keeps the timeouts in `timeout_<limit in seconds>.txt`. A plain `timeout.txt`, as
`cargo mutants` writes it, does not say its limit: among the earlier results it counts as shorter.
"""

import argparse
import re
import signal
import subprocess
import sys
from pathlib import Path

# "retest": timed out under a shorter limit than the present one
KINDS = ("caught", "unviable", "missed", "timeout", "retest")
DONE = ("caught", "unviable", "missed", "timeout")
# seconds that an interrupted command has to stop
GRACE = 300


def lines(path):
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x]


def load(root, limit, plain="retest"):
    """mutant -> kind, from the result lists under `root`. `plain` is the kind of a `timeout.txt`."""
    found = {}
    for path in sorted(Path(root).rglob("*.txt")):
        timeout = re.fullmatch(r"timeout_(\d+)", path.stem)
        if timeout:
            kind = "timeout" if int(timeout[1]) >= limit else "retest"
        elif path.stem == "timeout":
            kind = plain
        elif path.stem in ("caught", "unviable", "missed"):
            kind = path.stem
        else:
            continue
        for mutant in lines(path):
            # of several results of a mutant, the first in the order of KINDS counts
            found[mutant] = min(kind, found.get(mutant, kind), key=KINDS.index)
    return found


def of_kind(state, *kinds):
    return sorted(m for m, kind in state.items() if kind in kinds)


def write(path, mutants):
    path.write_text("".join(m + "\n" for m in mutants), encoding="utf-8")


def save(state, root, limit):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    names = {"timeout": f"timeout_{limit}", "retest": "timeout"}
    for kind in KINDS:
        write(root / f"{names.get(kind, kind)}.txt", of_kind(state, kind))


def prepare(args):
    listed = set(lines(Path(args.list)))
    # a mutant whose code moved or changed has another name: it is tested again
    previous = load(args.previous, args.timeout)
    state = {m: k for m, k in previous.items() if m in listed}
    if previous and not state:
        sys.exit(f"none of the {len(previous)} earlier results is of a listed mutant")
    save(state, args.state, args.timeout)
    stale = sorted(previous.keys() - listed)
    write(Path(args.state) / "stale.txt", stale)
    out = Path(args.mutants_out)
    out.mkdir(parents=True, exist_ok=True)
    skip = of_kind(state, *DONE)
    write(out / "previously_caught.txt", skip)
    print(
        f"{len(listed)} mutants, {len(skip)} done in earlier runs of this pass; "
        f"{len(stale)} earlier results match no mutant any more"
    )


def run(args):
    process = subprocess.Popen(args.argv)
    try:
        sys.exit(process.wait(args.minutes * 60))
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
    try:
        process.wait(GRACE)
    except subprocess.TimeoutExpired:
        print(f"not stopped {GRACE} s after the interrupt: killed", flush=True)
        process.kill()
        process.wait()
    sys.exit(124)


def finish(args):
    listed = set(lines(Path(args.list)))
    before = load(args.state, args.timeout)
    stale = lines(Path(args.state) / "stale.txt")
    # the shards ran under the present limit
    shards = load(args.shards, args.timeout, plain="timeout")
    tested = {m: k for m, k in shards.items() if m in listed}
    state = {**before, **tested}
    save(state, args.out, args.timeout)

    skipped = len(of_kind(before, *DONE))
    n = {kind: len(of_kind(tested, kind)) for kind in KINDS}
    total = {kind: len(of_kind(state, kind)) for kind in KINDS}
    missing = len(listed) - len(state)
    print("## Mutants: `colmat-base` to `colmat-core`\n")
    if missing == 0 and total["retest"] == 0:
        print("**The pass is complete.**\n")
    print("| | Mutants |\n|---|---:|")
    print(f"| All | {len(listed)} |")
    print(f"| Skipped, done in earlier runs of this pass | {skipped} |")
    print(f"| Tested in this run | {len(tested)} |")
    print(f"| Left: no result yet | {missing} |")
    print(f"| Left: timed out under a limit below {args.timeout} s | {total['retest']} |")
    print(f"| Earlier results that match no mutant any more | {len(stale)} |")
    print(f"\n| | Caught | Missed | Unviable | Timeout ({args.timeout} s) |")
    print("|---|---:|---:|---:|---:|")
    for name, c in (("This run", n), ("This pass", total)):
        print(
            f"| {name} | {c['caught']} | {c['missed']} | {c['unviable']} | {c['timeout']} |"
        )
    for kind, title in (("missed", "Missed"), ("timeout", "Timed out")):
        mutants = of_kind(tested, kind)
        if mutants:
            print(f"\n<details><summary>{title} in this run</summary>\n\n```text")
            print("\n".join(mutants))
            print("```\n\n</details>")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for function, options in (
        (prepare, ("--list", "--previous", "--state", "--mutants-out")),
        (finish, ("--list", "--state", "--shards", "--out")),
    ):
        command = commands.add_parser(function.__name__)
        command.set_defaults(function=function)
        for option in options:
            command.add_argument(option, required=True)
        command.add_argument("--timeout", type=int, required=True)
    command = commands.add_parser("run")
    command.set_defaults(function=run)
    command.add_argument("--minutes", type=float, required=True)
    command.add_argument("argv", nargs="+")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
