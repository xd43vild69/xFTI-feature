"""Terminal entry point for remote (RunPod) training: `python -m feature_pipeline.cli.remote`.

Commands: `init` (first-time setup), `validate` and `dry-run`. `run` and `sweep` come with the
real RunPod/SSH adapters (see orchestrator/adapters.py). Exit codes: 0 all clear, 1 a check failed, 2 the config
could not be loaded.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from feature_pipeline.application.remote_init import (
    DEFAULTS_FILE,
    ConsolePrompter,
    InitAborted,
    Prompter,
    run_init,
)
from feature_pipeline.application.remote_preflight import ConfigLoadError, load_config, run_preflight
from feature_pipeline.domain.preflight import PreflightReport
from feature_pipeline.orchestrator.plan import build_plan, format_plan

_MARK = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}


def format_report(report: PreflightReport) -> str:
    lines = []
    for c in report.checks:
        lines.append(f"[{_MARK[c.status]}] {c.id}: {c.message}")
        if c.hint and c.status != "ok":
            lines.append(f"        -> {c.hint}")
    lines.append("")
    lines.append(
        f"{len(report.failures)} failure(s), {len(report.warnings)} warning(s): "
        + ("ready to launch" if report.ok else "NOT ready, nothing was started")
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, prompter: Prompter | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xfti-remote")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check the config and everything a run needs; creates nothing")
    v.add_argument("config", type=Path)
    v.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    dr = sub.add_parser("dry-run", help="validate, then show what would be uploaded and the most it could cost")
    dr.add_argument("config", type=Path)
    dr.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    i = sub.add_parser("init", help="first-time setup: asks for what is missing and writes the config")
    i.add_argument("config", type=Path, nargs="?", default=Path("remote.toml"))
    i.add_argument("--full", action="store_true", help="a real run (default is a smoke run that stops after the pre-cache)")
    i.add_argument("--advanced", action="store_true", help="ask for everything: name, mode, image, price, hours, variables")
    i.add_argument("--dataset", help="folder with images and captions (remembered for next time)")
    i.add_argument("--output", help="folder for the LoRA (remembered for next time)")
    args = parser.parse_args(argv)

    if args.command == "init":
        if prompter is None and not sys.stdin.isatty():
            print("error: init asks questions and needs an interactive terminal", file=sys.stderr)
            return 2
        try:
            config = run_init(prompter or ConsolePrompter(), args.config, defaults_path=DEFAULTS_FILE,
                              advanced=args.advanced, full=args.full, dataset=args.dataset, output=args.output)
        except (InitAborted, KeyboardInterrupt, EOFError) as e:
            print(f"stopped: {e}" if str(e) else "stopped", file=sys.stderr)
            return 1
        print(format_report(run_preflight(config, offline=True)))
        return 0

    try:
        config = load_config(args.config)
    except ConfigLoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    report = run_preflight(config, offline=args.offline)
    print(format_report(report))
    if args.command == "dry-run" and report.ok:
        print()
        print(format_plan(build_plan(config)))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
