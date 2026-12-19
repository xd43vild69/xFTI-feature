"""Measure the pod's download speed before committing to ~110 GB of downloads.

RunPod publishes no bandwidth figure and user reports range from single-digit to hundreds
of Mbps, so the pod measures its own: it streams the start of the largest file it is about
to fetch for a few seconds, discards the bytes, and compares the projected total time with
the time the run has left. A slow host then costs seconds of GPU billing rather than hours.

Standard library only. The token is sent to huggingface.co and dropped on any redirect to
another host (HF serves files from a CDN), so it is never forwarded.
"""

from __future__ import annotations

import fnmatch
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

from feature_pipeline.pod.model_plan import Download

HF = "https://huggingface.co"
LISTING_PAGE_LIMIT = 1000  # the tree API pages at this size; a full page may mean a partial listing
DEFAULT_SECONDS = 15.0
DEFAULT_MAX_BYTES = 2 * 1024**3
_CHUNK = 1024 * 1024


class ProbeError(Exception):
    """The probe could not complete (auth, missing repo, no network). Never carries the token."""


@dataclass(frozen=True)
class ProbeReport:
    mbps: float
    total_bytes: int
    estimated_seconds: float
    approximate: bool  # a listing may have been cut at the page limit
    ok: bool
    reason: str = ""


Listing = list[dict[str, Any]]
Lister = Callable[[str, str], Listing]
Measurer = Callable[[str, str, float, int], tuple[int, float]]


class _DropAuthOnForeignRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_opener = urllib.request.build_opener(_DropAuthOnForeignRedirect)


def list_repo(repo: str, token: str) -> Listing:
    req = urllib.request.Request(
        f"{HF}/api/models/{repo}/tree/main?recursive=true",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "xfti-pod"},
    )
    try:
        with _opener.open(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise ProbeError(f"{repo}: HTTP {e.code}") from None
    except (OSError, ValueError):
        raise ProbeError(f"{repo}: unreachable") from None
    if not isinstance(data, list):
        raise ProbeError(f"{repo}: unexpected listing")
    return [e for e in data if isinstance(e, dict) and e.get("type") == "file"]


def measure_stream(url: str, token: str, seconds: float, max_bytes: int) -> tuple[int, float]:
    """Read the start of `url` until `seconds` or `max_bytes`; return (bytes, elapsed since first byte)."""
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "xfti-pod"})
    try:
        resp: IO[bytes]
        with _opener.open(req, timeout=30) as resp:
            first = resp.read(1)  # connection, TLS and redirect are not bandwidth
            if not first:
                raise ProbeError("empty response")
            start = time.monotonic()
            got = 1
            while got < max_bytes and time.monotonic() - start < seconds:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                got += len(chunk)
            return got, max(time.monotonic() - start, 1e-6)
    except urllib.error.HTTPError as e:
        raise ProbeError(f"probe download: HTTP {e.code}") from None
    except OSError:
        raise ProbeError("probe download: unreachable") from None


def _selected(listing: Listing, item: Download) -> Listing:
    out = []
    for e in listing:
        path = str(e.get("path", ""))
        if item.allow is not None and not any(fnmatch.fnmatch(path, p) for p in item.allow):
            continue
        if any(fnmatch.fnmatch(path, p) for p in item.ignore):
            continue
        out.append(e)
    return out


def plan_bytes(listings: dict[str, Listing], downloads: list[Download]) -> int:
    """Bytes the given downloads would fetch (the same allow/ignore globs the downloader uses)."""
    return sum(int(e.get("size", 0)) for d in downloads for e in _selected(listings[d.repo], d))


def pick_probe_file(listings: dict[str, Listing], downloads: list[Download]) -> tuple[str, str]:
    """(repo, path) of the largest file about to be downloaded."""
    best: tuple[int, str, str] | None = None
    for d in downloads:
        for e in _selected(listings[d.repo], d):
            size = int(e.get("size", 0))
            if best is None or size > best[0]:
                best = (size, d.repo, str(e["path"]))
    if best is None:
        raise ProbeError("nothing to download")
    return best[1], best[2]


def run_probe(
    downloads: list[Download],
    token: str,
    *,
    min_mbps: float,
    max_fraction: float,
    seconds_left: float,
    lister: Lister = list_repo,
    measurer: Measurer = measure_stream,
    seconds: float = DEFAULT_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> ProbeReport:
    listings = {repo: lister(repo, token) for repo in dict.fromkeys(d.repo for d in downloads)}
    approximate = any(len(v) >= LISTING_PAGE_LIMIT for v in listings.values())
    total = plan_bytes(listings, downloads)
    repo, path = pick_probe_file(listings, downloads)
    got, elapsed = measurer(f"{HF}/{repo}/resolve/main/{urllib.parse.quote(path)}", token, seconds, max_bytes)
    mbps = got * 8 / elapsed / 1e6
    estimate = total * 8 / (mbps * 1e6) if mbps > 0 else float("inf")

    reason = ""
    if mbps < min_mbps:
        reason = f"{mbps:.0f} Mbps is below the minimum of {min_mbps:.0f}"
    elif estimate > max_fraction * seconds_left:
        reason = f"downloads would take ~{estimate / 60:.0f} min, over {max_fraction:.0%} of the {seconds_left / 60:.0f} min left"
    return ProbeReport(mbps, total, estimate, approximate, not reason, reason)
