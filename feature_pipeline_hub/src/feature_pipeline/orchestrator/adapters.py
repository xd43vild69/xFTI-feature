"""The real RunPod and SSH adapters. NOT IMPLEMENTED, on purpose.

They are the only parts of the orchestrator that must be written against the real services,
and those cannot be checked until there is a RunPod account and a pod to try them on. The
rest of the package is written and tested against `interfaces.py`, so when these are filled in
they only have to satisfy the same few methods.

Things to settle when writing them (see docs/REMOTE_TRAINING.md):
  * RunPod: the endpoints and auth for create / get / list / terminate (the REST URL the
    preflight probes was written from memory), how a pod's SSH host and port are reported,
    and whether a key scoped to one pod exists.
  * SSH: how the host key is pinned (RunPod gives no fingerprint to compare with; trust on
    first use inside one run is the fallback), `StrictHostKeyChecking` with a throwaway
    known_hosts file, and keeping stdin for the envelope out of any log.
"""

from __future__ import annotations

from pathlib import Path

from feature_pipeline.orchestrator.interfaces import Pod, PodSpec, RemoteSession

_MESSAGE = "not implemented: needs a verified RunPod/SSH setup (see orchestrator/adapters.py)"


class RestRunpodClient:
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key  # never logged or included in an error

    def create_pod(self, spec: PodSpec) -> Pod:
        raise NotImplementedError(_MESSAGE)

    def get_pod(self, pod_id: str) -> Pod | None:
        raise NotImplementedError(_MESSAGE)

    def list_pods(self) -> list[Pod]:
        raise NotImplementedError(_MESSAGE)

    def terminate_pod(self, pod_id: str) -> None:
        raise NotImplementedError(_MESSAGE)

    def __repr__(self) -> str:
        return "RestRunpodClient(api_key=<hidden>)"


class OpenSshSessionFactory:
    def __init__(self, private_key: Path) -> None:
        self._private_key = private_key

    def open(self, pod: Pod) -> RemoteSession:
        raise NotImplementedError(_MESSAGE)

