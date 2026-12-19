"""The adapters to the real world: a pod the user created, and OpenSSH.

`ManualPodClient`: the user creates the pod in the RunPod console and hands over its address.
It is a `RunpodClient` that never talks to RunPod, so nothing here can spend money, and whose
`terminate_pod` refuses: a pod this tool did not create is never destroyed by it.

`OpenSshSessionFactory`: SSH through the system `ssh` binary, one process per call, with a
throwaway known_hosts file. The first connection of a run records the host key and every later
one must match it (trust on first use within one run: RunPod gives no fingerprint to compare
with). Files move as `cat` over the same connection, so neither side needs sftp or scp.

`RestRunpodClient` stays unimplemented: creating pods through the API is not needed while the
user creates them, and it is the one part that could spend money by mistake.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from feature_pipeline.orchestrator.interfaces import Pod, PodSpec, RemoteSession

_HOST = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")  # cannot start with "-": it would be an ssh option


class AdapterError(Exception):
    """A message safe to show: it never contains a key, a token or the dataset's content."""


def parse_pod_address(text: str) -> tuple[str, int]:
    """`host:port` as RunPod shows it for SSH over TCP, e.g. `203.0.113.7:40022`."""
    host, sep, port_text = text.strip().rpartition(":")
    if not sep or not port_text.isdigit() or not 1 <= int(port_text) <= 65535:
        raise AdapterError("the pod address is `host:port`, e.g. 203.0.113.7:40022 "
                           "(RunPod shows it under Connect > Direct TCP ports)")
    if not _HOST.match(host):
        raise AdapterError("that host is not a valid address")
    return host, int(port_text)


class ManualPodClient:
    """A pod the user made. Always 'running'; it cannot be created or destroyed from here."""

    def __init__(self, host: str, port: int) -> None:
        self._pod = Pod(id=f"manual:{host}:{port}", name="manual", status="running", host=host, ssh_port=port)

    def create_pod(self, spec: PodSpec) -> Pod:
        return self._pod

    def get_pod(self, pod_id: str) -> Pod | None:
        return self._pod if pod_id == self._pod.id else None

    def list_pods(self) -> list[Pod]:
        return [self._pod]

    def terminate_pod(self, pod_id: str) -> None:
        raise AdapterError("this pod was created by you: destroy it in the RunPod console")


class RestRunpodClient:
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key  # never logged or included in an error

    def _unsupported(self) -> AdapterError:
        return AdapterError("creating pods from here is not implemented; create the pod in the RunPod "
                            "console and use `run --pod host:port`")

    def create_pod(self, spec: PodSpec) -> Pod:
        raise self._unsupported()

    def get_pod(self, pod_id: str) -> Pod | None:
        raise self._unsupported()

    def list_pods(self) -> list[Pod]:
        raise self._unsupported()

    def terminate_pod(self, pod_id: str) -> None:
        raise self._unsupported()

    def __repr__(self) -> str:
        return "RestRunpodClient(api_key=<hidden>)"


Popen = Callable[..., "subprocess.Popen[Any]"]


class OpenSshSession:
    def __init__(self, pod: Pod, private_key: Path, workdir: Path, *, ssh: str = "ssh",
                 keygen: str = "ssh-keygen", popen: Popen = subprocess.Popen) -> None:
        self._known_hosts = workdir / "known_hosts"
        self._workdir, self._popen, self._keygen = workdir, popen, keygen
        self._argv = [
            ssh, "-i", str(private_key), "-p", str(pod.ssh_port),
            "-o", "IdentitiesOnly=yes",          # offer only this key, not every key in the agent
            "-o", "BatchMode=yes",               # never wait for a password or passphrase prompt
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self._known_hosts}",
            "-o", "GlobalKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", "-o", "ConnectTimeout=20",
            "-o", "LogLevel=ERROR",
            f"root@{pod.host}",
        ]

    def host_fingerprint(self) -> str:
        if not self._known_hosts.exists():
            self.run("true")
        done = subprocess.run([self._keygen, "-lf", str(self._known_hosts)], capture_output=True, text=True, check=False)
        parts = done.stdout.split()
        return parts[1] if done.returncode == 0 and len(parts) > 1 else ""

    def run(self, command: str, *, stdin_text: str | None = None,
            on_line: Callable[[str], None] | None = None) -> int:
        proc = self._popen([*self._argv, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdin is not None and proc.stdout is not None
        try:
            if stdin_text is not None:
                proc.stdin.write(stdin_text)  # the envelope: it goes through this pipe and nowhere else
        except BrokenPipeError:
            pass  # the remote command ended early; its exit code says why
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        for line in proc.stdout:
            if on_line is not None:
                on_line(line.rstrip("\n"))
        return int(proc.wait())

    def _pipe(self, command: str, *, stdin: IO[bytes] | None = None, stdout: IO[bytes] | None = None) -> int:
        proc = self._popen([*self._argv, command], stdin=stdin if stdin is not None else subprocess.DEVNULL,
                           stdout=stdout if stdout is not None else subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return int(proc.wait())

    def upload(self, local: Path, remote: str) -> None:
        with local.open("rb") as f:
            code = self._pipe(f"cat > {shlex.quote(remote)}", stdin=f)
        if code != 0:
            raise OSError(f"upload failed (ssh exit {code}); check the connection and that the pod is running")

    def download(self, remote: str, local: Path) -> None:
        partial = local.with_name(local.name + ".part")
        try:
            with partial.open("wb") as f:
                code = self._pipe(f"cat {shlex.quote(remote)}", stdout=f)
            if code != 0:
                raise OSError(f"download failed (ssh exit {code})")
            partial.replace(local)
        finally:
            partial.unlink(missing_ok=True)

    def close(self) -> None:
        pass


class OpenSshSessionFactory:
    def __init__(self, private_key: Path, *, ssh: str = "ssh", keygen: str = "ssh-keygen",
                 popen: Popen = subprocess.Popen) -> None:
        self._private_key = private_key.expanduser()
        self._ssh, self._keygen, self._popen = ssh, keygen, popen
        self._dirs: list[Path] = []

    def open(self, pod: Pod) -> RemoteSession:
        workdir = Path(tempfile.mkdtemp(prefix="xfti-ssh-"))
        workdir.chmod(0o700)
        self._dirs.append(workdir)
        session = OpenSshSession(pod, self._private_key, workdir, ssh=self._ssh, keygen=self._keygen,
                                 popen=self._popen)
        # Fail here, with a useful message, rather than at the first upload.
        if session.run("true") != 0:
            raise OSError(f"could not log in to {pod.host}:{pod.ssh_port}. Check the address, that the pod is "
                          f"running, and that the key is registered in RunPod and loaded: ssh-add {self._private_key}")
        return session

    def cleanup(self) -> None:
        for d in self._dirs:
            shutil.rmtree(d, ignore_errors=True)
        self._dirs.clear()
