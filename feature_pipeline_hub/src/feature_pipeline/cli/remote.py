"""Terminal entry point for remote (RunPod) training: `python -m feature_pipeline.cli.remote`.

Only `validate` exists so far. Exit codes: 0 all clear, 1 a check failed, 2 the config
could not be loaded.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from feature_pipeline.application.remote_preflight import ConfigLoadError, load_config, run_preflight
from feature_pipeline.domain.preflight import PreflightReport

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xfti-remote")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check the config and everything a run needs; creates nothing")
    v.add_argument("config", type=Path)
    v.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigLoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    report = run_preflight(config, offline=args.offline)
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
