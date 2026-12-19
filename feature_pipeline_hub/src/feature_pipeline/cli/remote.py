"""Terminal entry point for remote (RunPod) training: `python -m feature_pipeline.cli.remote`.

Commands: `init` (first-time setup), `validate`, `dry-run` and `secrets` (keep the tokens on this machine). `run` and `sweep` come with the
real RunPod/SSH adapters (see orchestrator/adapters.py). Exit codes: 0 all clear, 1 a check failed, 2 the config
could not be loaded.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from collections.abc import Callable, Mapping, Sequence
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
from feature_pipeline.domain.remote_config import RemoteRunConfig
from feature_pipeline.infrastructure.remote_secrets import (
    SECRETS_FILE,
    SecretsError,
    forget_secret,
    resolve_secrets,
    save_secret,
    stored_names,
)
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


def _hidden_ask(name: str) -> str:
    return getpass.getpass(f"{name} (typed hidden): ")


def _offer_save(name: str) -> bool:
    answer = input(f"Save it in {SECRETS_FILE} (readable only by you) so you are not asked again? (y/N): ")
    return answer.strip().lower() in ("y", "yes", "s", "si", "sí")


def _environment(
    config: RemoteRunConfig,
    environ: Mapping[str, str],
    secrets_path: Path,
    ask: Callable[[str], str] | None,
    offer: Callable[[str], bool] | None,
) -> dict[str, str]:
    """The process environment plus the two secrets the run needs, found where the user keeps them."""
    names = [config.runpod.api_key_env, config.huggingface.token_env]
    resolved = resolve_secrets(names, environ, secrets_path, ask=ask, offer_save=offer)
    for name in names:
        if name in resolved.sources:
            print(f"  {name}: from {resolved.sources[name]}")
    return {**environ, **resolved.values}


def _secrets_command(args: argparse.Namespace, path: Path, ask: Callable[[str], str] | None) -> int:
    try:
        if args.action == "list":
            names = stored_names(path)
            print("\n".join(f"{n} (stored in {path})" for n in names) if names else f"nothing stored in {path}")
        elif args.action == "set":
            typed = (ask or _hidden_ask)(args.name)
            save_secret(path, args.name, typed)
            print(f"{args.name} saved in {path} (mode 600)")
        else:
            print(f"{args.name} forgotten" if forget_secret(path, args.name) else f"{args.name} was not stored")
    except SecretsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def main(
    argv: Sequence[str] | None = None,
    prompter: Prompter | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    secrets_path: Path = SECRETS_FILE,
    secret_ask: Callable[[str], str] | None = None,
    secret_offer: Callable[[str], bool] | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="xfti-remote")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check the config and everything a run needs; creates nothing")
    v.add_argument("config", type=Path)
    v.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    dr = sub.add_parser("dry-run", help="validate, then show what would be uploaded and the most it could cost")
    dr.add_argument("config", type=Path)
    dr.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    sec = sub.add_parser("secrets", help="keep the RunPod and Hugging Face tokens on this machine (mode 600 file)")
    sec.add_argument("action", choices=["list", "set", "forget"])
    sec.add_argument("name", nargs="?", help="variable name, e.g. HF_TOKEN (not needed for list)")
    i = sub.add_parser("init", help="first-time setup: asks for what is missing and writes the config")
    i.add_argument("config", type=Path, nargs="?", default=Path("remote.toml"))
    i.add_argument("--full", action="store_true", help="a real run (default is a smoke run that stops after the pre-cache)")
    i.add_argument("--advanced", action="store_true", help="ask for everything: name, mode, image, price, hours, variables")
    i.add_argument("--dataset", help="folder with images and captions (remembered for next time)")
    i.add_argument("--output", help="folder for the LoRA (remembered for next time)")
    args = parser.parse_args(argv)
    env_now = os.environ if environ is None else environ
    interactive = secret_ask is not None or sys.stdin.isatty()

    if args.command == "secrets":
        if args.action != "list" and not args.name:
            print("error: say which secret, e.g. `secrets set HF_TOKEN`", file=sys.stderr)
            return 2
        return _secrets_command(args, secrets_path, secret_ask)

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
    try:
        env = _environment(config, env_now, secrets_path,
                           secret_ask or (_hidden_ask if interactive else None),
                           secret_offer or (_offer_save if interactive else None))
    except SecretsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    report = run_preflight(config, offline=args.offline, env=env)
    print(format_report(report))
    if args.command == "dry-run" and report.ok:
        print()
        print(format_plan(build_plan(config)))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
