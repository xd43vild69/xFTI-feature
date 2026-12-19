import pytest
from pydantic import ValidationError

from feature_pipeline.domain.remote_config import (
    CryptoSection,
    HuggingfaceSection,
    RunpodSection,
    RunSection,
    find_secrets,
)

RECIPIENT = "age1" + "q" * 58


def test_cloud_other_than_secure_is_rejected():
    with pytest.raises(ValidationError):
        RunpodSection(cloud="community", max_price_per_hour=1, image="reg/x:1.0.0")  # type: ignore[arg-type]


@pytest.mark.parametrize("image", ["reg/x", "reg/x:latest", "reg:5000/x"])
def test_image_must_pin_a_version(image):
    with pytest.raises(ValidationError):
        RunpodSection(max_price_per_hour=1, image=image)


def test_image_accepts_tag_and_digest():
    RunpodSection(max_price_per_hour=1, image="reg:5000/x:1.2.3")
    RunpodSection(max_price_per_hour=1, image="reg/x@sha256:" + "a" * 64)


def test_runtime_cap_has_a_ceiling():
    with pytest.raises(ValidationError):
        RunpodSection(max_price_per_hour=1, image="reg/x:1", max_runtime_hours=48)


def test_disk_below_the_precache_floor_is_rejected_whatever_the_run():
    with pytest.raises(ValidationError):
        RunpodSection(max_price_per_hour=1, image="reg/x:1", container_disk_gb=80)


def test_env_field_rejects_a_pasted_token():
    with pytest.raises(ValidationError):
        HuggingfaceSection(token_env="hf_" + "a" * 30)


def test_private_age_key_is_refused_as_recipient():
    with pytest.raises(ValidationError, match="PRIVATE"):
        CryptoSection(age_identity="k", age_recipient="AGE-SECRET-KEY-1ABC")


def test_recipient_must_look_like_age_public_key():
    CryptoSection(age_identity="k", age_recipient=RECIPIENT)
    with pytest.raises(ValidationError):
        CryptoSection(age_identity="k", age_recipient="age1short")


def test_run_name_is_filename_safe():
    with pytest.raises(ValidationError):
        RunSection(name="../escape")


def test_find_secrets_reports_kind_not_content():
    found = find_secrets("token = hf_" + "A" * 30 + "\nAGE-SECRET-KEY-1QQQ")
    assert found == ["age private key", "Hugging Face token"]
    assert find_secrets("nothing here") == []


def test_network_gate_has_sane_defaults_and_bounds():
    r = RunpodSection(max_price_per_hour=1, image="reg/x:1")
    assert (r.min_download_mbps, r.max_download_fraction) == (100.0, 0.4)
    with pytest.raises(ValidationError):
        RunpodSection(max_price_per_hour=1, image="reg/x:1", max_download_fraction=0)
    with pytest.raises(ValidationError):
        RunpodSection(max_price_per_hour=1, image="reg/x:1", min_download_mbps=-1)


def _config(**over):
    from feature_pipeline.domain.remote_config import RemoteRunConfig

    data = {
        "run": {"name": "t-001", "mode": "smoke"},
        "dataset": {"path": "/d"}, "output": {"dir": "/o"},
        "crypto": {"age_identity": "/i", "age_recipient": RECIPIENT},
        "runpod": {"max_price_per_hour": 1, "image": "reg/x:1.0.0", "container_disk_gb": 200},
        "ssh": {"private_key": "/k"},
    }
    for section, values in over.items():
        data[section] = {**data[section], **values}
    return RemoteRunConfig.model_validate(data)


def test_a_run_that_trains_needs_150_gb():
    for disk in (89, 100, 149):
        with pytest.raises(ValidationError):
            _config(runpod={"container_disk_gb": disk})
    assert _config(runpod={"container_disk_gb": 150}).runpod.container_disk_gb == 150


def test_stopping_after_the_precache_allows_a_smaller_disk_but_not_below_90():
    cfg = _config(run={"stop_after": "precache"}, runpod={"container_disk_gb": 100})
    assert cfg.run.stop_after == "precache" and cfg.runpod.container_disk_gb == 100
    with pytest.raises(ValidationError):
        _config(run={"stop_after": "precache"}, runpod={"container_disk_gb": 89})


def test_a_real_run_cannot_stop_early():
    with pytest.raises(ValidationError, match="smoke"):
        _config(run={"mode": "full", "stop_after": "precache"})


def test_stop_after_defaults_to_the_whole_run():
    assert _config().run.stop_after == "full"


def test_a_post_quantum_recipient_gets_a_message_that_says_what_to_do():
    with pytest.raises(ValidationError, match=r"age-keygen -pq=false"):
        CryptoSection(age_identity="/k", age_recipient="age1pq1" + "q" * 100)
