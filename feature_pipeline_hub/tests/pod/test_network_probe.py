import urllib.request

import pytest

from feature_pipeline.pod.model_plan import Download, precache_downloads, train_downloads
from feature_pipeline.pod.network_probe import (
    ProbeError,
    _DropAuthOnForeignRedirect,
    pick_probe_file,
    plan_bytes,
    run_probe,
)

GB = 10**9
LISTINGS = {
    "org/base": [
        {"type": "file", "path": "text_encoder/model.safetensors", "size": 48 * GB},
        {"type": "file", "path": "transformer/model.safetensors", "size": 38 * GB},
        {"type": "file", "path": "vae/model.safetensors", "size": 1 * GB},
        {"type": "file", "path": "model_index.json", "size": 1000},
        {"type": "file", "path": "weights.bin", "size": 5 * GB},
    ],
    "org/nf4": [
        {"type": "file", "path": "weights/w.safetensors", "size": 6 * GB},
        {"type": "file", "path": "text_encoder_NF4/x.safetensors", "size": 8 * GB},
        {"type": "file", "path": "index.json", "size": 100},
    ],
}
ALL = precache_downloads("org/base", "org/nf4") + train_downloads("org/base", "org/nf4")


def test_plan_counts_what_the_downloader_would_fetch():
    # base minus transformer (stage 1) + transformer (stage 2) = whole base minus *.bin;
    # nf4: index.json and weights/ only, never text_encoder_NF4.
    assert plan_bytes(LISTINGS, ALL) == (48 + 38 + 1 + 6) * GB + 1000 + 100 + 100
    assert plan_bytes(LISTINGS, precache_downloads("org/base", "org/nf4")) == 49 * GB + 1000 + 100


def test_probe_file_is_the_largest_one_to_be_downloaded():
    assert pick_probe_file(LISTINGS, ALL) == ("org/base", "text_encoder/model.safetensors")
    only_nf4 = [Download("org/nf4", ["weights/*"], [])]
    assert pick_probe_file(LISTINGS, only_nf4) == ("org/nf4", "weights/w.safetensors")
    with pytest.raises(ProbeError):
        pick_probe_file(LISTINGS, [Download("org/nf4", ["nothing/*"], [])])


def _probe(mbps, **kw):
    # 10 s at `mbps` Mbps
    measurer = lambda url, tok, secs, mx: (int(mbps * 1e6 / 8 * 10), 10.0)  # noqa: E731
    args = dict(min_mbps=200, max_fraction=0.5, seconds_left=4 * 3600, lister=lambda r, t: LISTINGS[r], measurer=measurer)
    return run_probe(ALL, "tok", **{**args, **kw})


def test_fast_network_passes_and_reports_an_estimate():
    r = _probe(2000)
    assert r.ok and round(r.mbps) == 2000
    assert r.estimated_seconds == pytest.approx(r.total_bytes * 8 / 2000e6, rel=0.01)


def test_below_the_minimum_fails_with_a_reason():
    r = _probe(100)
    assert not r.ok and "below the minimum" in r.reason


def test_projected_time_over_the_budget_fails_even_above_the_minimum():
    r = _probe(300, seconds_left=3600)  # 300 Mbps passes the minimum, but ~50 min > 50 % of 60 min
    assert not r.ok and "of the 60 min left" in r.reason


def test_the_measurer_gets_the_url_of_the_largest_file_and_the_token():
    seen = []

    def measurer(url, token, secs, mx):
        seen.append((url, token))
        return 10**9, 1.0

    run_probe(ALL, "tok", min_mbps=0, max_fraction=1, seconds_left=1e9,
              lister=lambda r, t: LISTINGS[r], measurer=measurer)
    assert seen == [("https://huggingface.co/org/base/resolve/main/text_encoder/model.safetensors", "tok")]


def test_token_is_dropped_on_a_redirect_to_another_host_only():
    h = _DropAuthOnForeignRedirect()
    req = urllib.request.Request("https://huggingface.co/a", headers={"Authorization": "Bearer SECRET"})
    foreign = h.redirect_request(req, None, 302, "Found", {}, "https://cdn.example.com/blob")
    same = h.redirect_request(req, None, 302, "Found", {}, "https://huggingface.co/b")
    assert foreign is not None and not foreign.has_header("Authorization")
    assert same is not None and same.get_header("Authorization") == "Bearer SECRET"
