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
from feature_pipeline.infrastructure.remote_checks import HttpGet
from feature_pipeline.orchestrator.adapters import (
    AdapterError,
    ManualPodClient,
    OpenSshSessionFactory,
    parse_pod_address,
)
from feature_pipeline.orchestrator.interfaces import SessionFactory
from feature_pipeline.orchestrator.run import Deps, OrchestrationError, execute_run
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


def _names_needed(config: RemoteRunConfig, manual_pod: bool) -> list[str]:
    return [config.huggingface.token_env] if manual_pod else [config.runpod.api_key_env, config.huggingface.token_env]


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
    manual_pod: bool = False,
) -> dict[str, str]:
    """The process environment plus the secrets the run needs, found where the user keeps them."""
    names = _names_needed(config, manual_pod)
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


def _run_on_manual_pod(
    config: RemoteRunConfig,
    address: str,
    env: Mapping[str, str],
    confirm: Callable[[str], bool] | None,
    factory: SessionFactory | None,
) -> int:
    try:
        host, port = parse_pod_address(address)
    except AdapterError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print()
    print(format_plan(build_plan(config)))
    print(f"\n  pod        {host}:{port}, created by you. This tool will NOT create, stop or destroy it:"
          "\n             it keeps billing until you destroy it in the RunPod console.")
    ask = confirm or (lambda q: input(f"{q} (y/N): ").strip().lower() in ("y", "yes", "s", "si", "sí"))
    if not ask(f"Connect to {host}:{port} and run {config.run.name}?"):
        print("stopped: nothing was sent")
        return 1
    ssh = factory or OpenSshSessionFactory(Path(config.ssh.private_key))
    try:
        result = execute_run(config, Deps(client=ManualPodClient(host, port), sessions=ssh, env=env,
                                          manage_pods=False, on_event=_show_event))
    except OrchestrationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        if isinstance(ssh, OpenSshSessionFactory):
            ssh.cleanup()
    print(f"\nresult: {result.outcome}")
    if result.received is not None:
        print(f"  saved in {Path(config.output.dir).expanduser() / config.run.name}: "
              + ", ".join(sorted(result.received.files)))
    if result.resume_dir is not None:
        print(f"  to continue this LoRA later: [run] resume_from = \"{result.resume_dir}\" and a higher total_steps")
    for note in result.notes:
        print(f"  note: {note}")
    print("\n!! The pod is STILL RUNNING and billing. Destroy it in the RunPod console when you are done.")
    return 0 if result.ok else 1


def _show_event(event: dict[str, object]) -> None:
    """Names and numbers only: the pod never reports a filename or a caption."""
    name = event.get("event")
    if name == "env":
        # What a new kind of GPU needs checked first: its architecture, memory and the NF4 kernel.
        keys = ("gpu", "capability", "vram_gb", "torch", "bnb_nf4", "ram_gb", "disk_free_gb")
        print("  pod: env " + " ".join(f"{k}={event[k]}" for k in keys if k in event))
        problems = event.get("problems")
        for problem in problems if isinstance(problems, list) else []:
            if isinstance(problem, dict):
                print(f"  pod:   [{problem.get('level')}] {problem.get('message')}")
        return
    if name not in ("phase", "dataset", "probe", "stopped", "failed", "done", "seal_failed", "sealed",
                    "checkpoint_sealed", "checkpoint_received", "checkpoint_seal_failed",
                    "resume", "resume_sealed", "resume_seal_failed"):
        return
    shown = ("name", "files", "mbps", "after", "phase", "reason", "exit_code", "index")
    detail = " ".join(f"{k}={event[k]}" for k in shown if k in event)
    print(f"  pod: {name} {detail}".rstrip())


def main(
    argv: Sequence[str] | None = None,
    prompter: Prompter | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    secrets_path: Path = SECRETS_FILE,
    secret_ask: Callable[[str], str] | None = None,
    secret_offer: Callable[[str], bool] | None = None,
    run_confirm: Callable[[str], bool] | None = None,
    ssh_factory: SessionFactory | None = None,
    http: HttpGet | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="xfti-remote")
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="check the config and everything a run needs; creates nothing")
    v.add_argument("config", type=Path)
    v.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    dr = sub.add_parser("dry-run", help="validate, then show what would be uploaded and the most it could cost")
    dr.add_argument("config", type=Path)
    dr.add_argument("--offline", action="store_true", help="skip the read-only network checks")
    rn = sub.add_parser("run", help="run on a pod YOU created: it connects over SSH and never creates or destroys anything")
    rn.add_argument("config", type=Path)
    rn.add_argument("--pod", required=True, metavar="HOST:PORT",
                    help="the pod's SSH address, from RunPod > Connect > Direct TCP ports")
    sec = sub.add_parser("secrets", help="keep the RunPod and Hugging Face tokens on this machine (mode 600 file)")
    sec.add_argument("action", choices=["list", "set", "forget"])
    sec.add_argument("name", nargs="?", help="variable name, e.g. HF_TOKEN (not needed for list)")
    i = sub.add_parser("init", help="first-time setup: asks for what is missing and writes the config")
    i.add_argument("config", type=Path, nargs="?", default=Path("remote.toml"))
    i.add_argument("--full", action="store_true", help="a real run (default is a smoke run that stops after the pre-cache)")
    i.add_argument("--advanced", action="store_true", help="ask for everything: name, mode, image, price, hours, variables")
    i.add_argument("--model", choices=["ltx23", "krea2"], default="ltx23",
                   help="which trainer the run uses (default ltx23); sets the [training] template and repos")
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
                              advanced=args.advanced, full=args.full, dataset=args.dataset, output=args.output,
                              model=args.model)
        except (InitAborted, KeyboardInterrupt, EOFError) as e:
            print(f"stopped: {e}" if str(e) else "stopped", file=sys.stderr)
            return 1
        # The tokens kept with `secrets set` count here too, without asking for any that are missing.
        try:
            init_env = _environment(config, env_now, secrets_path, None, None)
        except SecretsError:
            init_env = dict(env_now)
        print(format_report(run_preflight(config, offline=True, env=init_env)))
        return 0

    try:
        config = load_config(args.config)
    except ConfigLoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    manual = args.command == "run"
    try:
        env = _environment(config, env_now, secrets_path,
                           secret_ask or (_hidden_ask if interactive else None),
                           secret_offer or (_offer_save if interactive else None), manual_pod=manual)
    except SecretsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    report = run_preflight(config, offline=False if manual else args.offline, env=env, needs_runpod=not manual,
                           **({"http": http} if http else {}))
    print(format_report(report))
    if manual:
        if not report.ok:
            return 1
        return _run_on_manual_pod(config, args.pod, env, run_confirm, ssh_factory)
    if args.command == "dry-run" and report.ok:
        print()
        print(format_plan(build_plan(config)))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
