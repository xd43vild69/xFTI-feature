from feature_pipeline.infrastructure import app_settings
from feature_pipeline.infrastructure.app_settings import AppSettings, display_path, save_app_settings


def _configure(tmp_path, monkeypatch, root="/home/me/lab", url="smb://10.0.0.5/lab"):
    monkeypatch.setenv("FTI_CONFIG_PATH", str(tmp_path / "cfg.json"))
    monkeypatch.delenv("FTI_SMB_LOCAL_ROOT", raising=False)
    monkeypatch.delenv("FTI_SMB_URL", raising=False)
    save_app_settings(AppSettings(smb_local_root=root, smb_url=url))


def test_a_path_under_the_share_is_shown_by_its_network_address(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)

    assert (
        display_path("/home/me/lab/x/runs/train-1/checkpoints")
        == "smb://10.0.0.5/lab/x/runs/train-1/checkpoints"
    )


def test_a_path_outside_the_share_is_left_alone(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)

    assert display_path("/mnt/other/runs") == "/mnt/other/runs"
    assert display_path("/home/me/lab-old/runs") == "/home/me/lab-old/runs"


def test_the_share_root_itself_and_trailing_slashes(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, root="/home/me/lab/", url="smb://10.0.0.5/lab/")

    assert display_path("/home/me/lab") == "smb://10.0.0.5/lab"


def test_nothing_configured_returns_the_path_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("FTI_CONFIG_PATH", str(tmp_path / "missing.json"))
    monkeypatch.delenv("FTI_SMB_LOCAL_ROOT", raising=False)
    monkeypatch.delenv("FTI_SMB_URL", raising=False)

    assert display_path("/home/me/lab/x") == "/home/me/lab/x"


def test_environment_variables_work_when_the_settings_do_not_say(tmp_path, monkeypatch):
    monkeypatch.setenv("FTI_CONFIG_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("FTI_SMB_LOCAL_ROOT", "/srv/share")
    monkeypatch.setenv("FTI_SMB_URL", "smb://host/share")

    assert display_path("/srv/share/a/b") == "smb://host/share/a/b"


def test_only_one_of_the_two_is_not_enough(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch, url=None)

    assert display_path("/home/me/lab/x") == "/home/me/lab/x"
