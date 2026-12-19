import os
import stat

import pytest

from feature_pipeline.cli.remote import main
from feature_pipeline.infrastructure.remote_secrets import (
    SecretsError,
    forget_secret,
    load_secrets,
    resolve_secrets,
    save_secret,
    stored_names,
)

TOKEN = "hf_" + "a" * 30
OTHER = "hf_" + "b" * 30


def _mode(path):
    return oct(stat.S_IMODE(path.stat().st_mode))


def test_a_saved_secret_is_private_from_the_first_byte_and_in_a_private_folder(tmp_path):
    path = tmp_path / "home" / ".xfti" / "secrets.toml"
    save_secret(path, "HF_TOKEN", TOKEN)
    assert _mode(path) == "0o600" and _mode(path.parent) == "0o700"
    assert load_secrets(path) == {"HF_TOKEN": TOKEN}


def test_saving_one_keeps_the_others_and_replaces_a_changed_one(tmp_path):
    path = tmp_path / "s.toml"
    save_secret(path, "HF_TOKEN", TOKEN)
    save_secret(path, "RUNPOD_API_KEY", "rpa_" + "c" * 30)
    save_secret(path, "HF_TOKEN", OTHER)
    assert load_secrets(path) == {"HF_TOKEN": OTHER, "RUNPOD_API_KEY": "rpa_" + "c" * 30}
    assert stored_names(path) == ["HF_TOKEN", "RUNPOD_API_KEY"]
    assert not list(tmp_path.glob("*.tmp"))


def test_forgetting_removes_only_that_one(tmp_path):
    path = tmp_path / "s.toml"
    save_secret(path, "HF_TOKEN", TOKEN)
    save_secret(path, "RUNPOD_API_KEY", "rpa_" + "c" * 30)
    assert forget_secret(path, "HF_TOKEN") and not forget_secret(path, "HF_TOKEN")
    assert stored_names(path) == ["RUNPOD_API_KEY"]


def test_a_file_other_users_can_read_is_refused_and_not_silently_fixed(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(f'HF_TOKEN = "{TOKEN}"\n')
    path.chmod(0o644)
    with pytest.raises(SecretsError, match="chmod 600") as e:
        load_secrets(path)
    assert TOKEN not in str(e.value) and _mode(path) == "0o644"
    with pytest.raises(SecretsError):
        save_secret(path, "RUNPOD_API_KEY", "x")


def test_a_broken_file_is_reported_without_echoing_its_content(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(f"{TOKEN} = = nonsense\n")
    path.chmod(0o600)
    with pytest.raises(SecretsError) as e:
        load_secrets(path)
    assert TOKEN not in str(e.value)


@pytest.mark.parametrize("bad", ["", "   ", "two words", "line\nbreak"])
def test_a_value_pasted_with_extra_text_is_refused(tmp_path, bad):
    with pytest.raises(SecretsError):
        save_secret(tmp_path / "s.toml", "HF_TOKEN", bad)


def test_only_environment_variable_names_are_accepted(tmp_path):
    with pytest.raises(SecretsError):
        save_secret(tmp_path / "s.toml", "hf token", TOKEN)


def test_the_environment_wins_over_the_file_and_the_file_over_asking(tmp_path):
    path = tmp_path / "s.toml"
    save_secret(path, "HF_TOKEN", TOKEN)
    save_secret(path, "RUNPOD_API_KEY", "rpa_" + "c" * 30)
    asked = []
    got = resolve_secrets(["HF_TOKEN", "RUNPOD_API_KEY"], {"HF_TOKEN": OTHER}, path,
                          ask=lambda n: asked.append(n) or "never")
    assert got.values == {"HF_TOKEN": OTHER, "RUNPOD_API_KEY": "rpa_" + "c" * 30}
    assert got.sources == {"HF_TOKEN": "the environment", "RUNPOD_API_KEY": str(path)}
    assert asked == []


def test_a_missing_secret_is_asked_and_saved_only_when_the_user_agrees(tmp_path):
    path = tmp_path / "s.toml"
    got = resolve_secrets(["HF_TOKEN"], {}, path, ask=lambda n: TOKEN, offer_save=lambda n: False)
    assert got.values == {"HF_TOKEN": TOKEN} and not path.exists()

    got = resolve_secrets(["HF_TOKEN"], {}, path, ask=lambda n: TOKEN, offer_save=lambda n: True)
    assert load_secrets(path) == {"HF_TOKEN": TOKEN} and "saved" in got.sources["HF_TOKEN"]
    # The next run does not ask.
    again = resolve_secrets(["HF_TOKEN"], {}, path, ask=lambda n: pytest.fail("asked again"))
    assert again.values == {"HF_TOKEN": TOKEN}


def test_with_nothing_to_ask_a_missing_secret_stays_missing(tmp_path):
    assert resolve_secrets(["HF_TOKEN"], {}, tmp_path / "s.toml").values == {}


def test_an_unreadable_file_does_not_matter_when_the_environment_has_everything(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text("x")
    path.chmod(0o644)
    assert resolve_secrets(["HF_TOKEN"], {"HF_TOKEN": TOKEN}, path).values == {"HF_TOKEN": TOKEN}


# ── the CLI ──────────────────────────────────────────────────────────────────


def test_secrets_set_list_and_forget(tmp_path, capsys):
    path = tmp_path / "s.toml"
    assert main(["secrets", "set", "HF_TOKEN"], secrets_path=path, secret_ask=lambda n: TOKEN) == 0
    assert main(["secrets", "list"], secrets_path=path) == 0
    out = capsys.readouterr().out
    assert "HF_TOKEN" in out and TOKEN not in out  # names, never values
    assert main(["secrets", "forget", "HF_TOKEN"], secrets_path=path) == 0
    assert stored_names(path) == []
    assert main(["secrets", "set"], secrets_path=path) == 2


def test_validate_finds_the_tokens_in_the_secrets_file_without_exporting_them(tmp_path, capsys):
    from tests.application.test_remote_preflight import _write  # reuse the valid config builder

    cfg = _write(tmp_path)
    path = tmp_path / "xfti" / "s.toml"
    save_secret(path, "RUNPOD_API_KEY", "rpa_" + "c" * 30)
    save_secret(path, "HF_TOKEN", TOKEN)
    code = main(["validate", str(cfg), "--offline"], environ={}, secrets_path=path)
    out = capsys.readouterr().out
    assert "env.RUNPOD_API_KEY" in out and "[FAIL] env." not in out
    assert "from " + str(path) in out and TOKEN not in out and "rpa_" + "c" * 30 not in out
    assert code in (0, 1)


def test_validate_asks_for_a_missing_token_and_remembers_it_when_told_to(tmp_path, capsys):
    from tests.application.test_remote_preflight import _write

    cfg = _write(tmp_path)
    path = tmp_path / "s.toml"
    main(["validate", str(cfg), "--offline"], environ={"RUNPOD_API_KEY": "rpa_" + "c" * 30}, secrets_path=path,
         secret_ask=lambda n: TOKEN, secret_offer=lambda n: True)
    assert load_secrets(path) == {"HF_TOKEN": TOKEN} and TOKEN not in capsys.readouterr().out


def test_a_loose_secrets_file_stops_validate_with_a_clear_error(tmp_path, capsys):
    from tests.application.test_remote_preflight import _write

    cfg = _write(tmp_path)
    path = tmp_path / "s.toml"
    path.write_text(f'HF_TOKEN = "{TOKEN}"\n')
    path.chmod(0o666)
    assert main(["validate", str(cfg), "--offline"], environ={}, secrets_path=path) == 2
    assert "chmod 600" in capsys.readouterr().err
