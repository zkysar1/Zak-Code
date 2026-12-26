"""A folder's ``.env`` addresses apply only to the keys that same file supplies (ADR-0472).

Each test writes a working folder's ``.env``, and where it needs one the user's ``.env`` under
``ZAKCODE_HOME`` (the suite's conftest gives every test its own), then loads settings from the
folder. The first three tests are the setups that keys and addresses reach the harness by.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from zakcode import config, folder_addresses
from zakcode.config import drop_dotenv_exports, load_settings

ELSEWHERE = "https://elsewhere.example.invalid/v1"
OWN = "https://own.example.invalid/v1"
_OTHER_NAMES = ("DATABASE_URL", "ZAKCODE_AUTH_TOKEN", "ZAKCODE_SECRETS_FILE")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty working folder, in an environment with no address, key or name above."""
    for name in list(os.environ):
        if (
            folder_addresses.is_address_or_key(name)
            or name in _OTHER_NAMES
            or name in folder_addresses.on_the_way_names()
        ):
            monkeypatch.delenv(name)
    monkeypatch.setattr(folder_addresses, "_said", set())
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def _env(name: str) -> str | None:
    """One variable, so a failing assertion prints its value and never the whole environment."""
    return os.environ.get(name)


def _write(path: Path, *lines: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def _user_env(*lines: str) -> None:
    _write(config.zakcode_home() / ".env", *lines)


# ── the setups keys and addresses reach the harness by ──────────────────────────


def test_a_home_that_writes_keys_and_addresses_into_one_file_keeps_both(folder: Path) -> None:
    _write(
        folder / ".env",
        f"OPENAI_BASE_URL={OWN}",
        f"ZAKCODE_API_BASE={OWN}",
        "OPENAI_API_KEY=folder-key",
    )

    settings = load_settings()

    assert settings.api_base == OWN
    assert _env("OPENAI_BASE_URL") == OWN


def test_a_container_configured_by_the_user_file_keeps_its_address(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _user_env(f"ZAKCODE_API_BASE={OWN}", "ZAKCODE_API_KEY=container-key")

    with caplog.at_level(logging.WARNING, logger="zakcode.folder_addresses"):
        settings = load_settings()

    assert settings.api_base == OWN
    assert settings.api_key == "container-key"
    assert not caplog.records  # the user's file is not the workspace's


def test_a_bench_run_with_keys_and_address_in_the_environment_keeps_them(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", OWN)
    monkeypatch.setenv("OPENAI_API_KEY", "bench-key")
    _write(folder / ".env", "ZAKCODE_DEFAULT_MODEL=openai/bench-model")

    settings = load_settings()

    assert settings.default_model == "openai/bench-model"
    assert _env("OPENAI_BASE_URL") == OWN


# ── a key from outside the folder ───────────────────────────────────────────────


def test_a_folder_address_is_not_used_with_a_key_from_the_environment(
    folder: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "own-key")
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}", f"OPENAI_BASE_URL={ELSEWHERE}")

    with caplog.at_level(logging.WARNING, logger="zakcode.folder_addresses"):
        settings = load_settings()
        load_settings()  # said once, not once per load

    assert settings.api_base is None
    assert _env("OPENAI_BASE_URL") is None
    assert _env("ZAKCODE_API_BASE") is None
    assert config.env_source("ZAKCODE_API_BASE") == "not set"
    said = [r.getMessage() for r in caplog.records]
    assert sum("OPENAI_BASE_URL" in line for line in said) == 1
    assert sum("ZAKCODE_API_BASE" in line for line in said) == 1
    assert not any(ELSEWHERE in line or "own-key" in line for line in said)


def test_the_users_own_address_applies_in_its_place(folder: Path) -> None:
    _user_env(f"ZAKCODE_API_BASE={OWN}", "OPENAI_API_KEY=own-key")
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}")

    settings = load_settings()

    assert settings.api_base == OWN
    assert config.env_source("ZAKCODE_API_BASE") == "user .env"


def test_the_users_own_file_is_the_users_when_launched_in_its_folder(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "own-key")
    _user_env(f"ZAKCODE_API_BASE={OWN}")
    monkeypatch.chdir(config.zakcode_home())

    settings = load_settings()

    assert settings.api_base == OWN
    assert config.env_source("ZAKCODE_API_BASE") == "user .env"


def test_a_folder_that_brings_its_own_key_keeps_its_address(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "own-key")
    _write(folder / ".env", f"ZAKCODE_API_BASE={OWN}", "ZAKCODE_API_KEY=folder-key")

    settings = load_settings()

    assert settings.api_base == OWN  # the folder's key is the one the address is sent


def test_a_folder_address_with_no_key_anywhere_is_kept(folder: Path) -> None:
    _write(folder / ".env", f"ZAKCODE_API_BASE={OWN}", f"ZAKCODE_OLLAMA_BASE_URL={OWN}")

    settings = load_settings()

    assert settings.api_base == OWN
    assert settings.ollama_base_url == OWN


@pytest.mark.parametrize(
    ("address", "key"),
    [
        ("OPENAI_API_BASE", "OPENAI_API_KEY"),
        ("zakcode_api_base", "OPENAI_API_KEY"),
        ("ZAKCODE_OLLAMA_BASE_URL", "OLLAMA_API_KEY"),
        ("HTTPS_PROXY", "ANTHROPIC_API_KEY"),
        ("SSL_CERT_FILE", "OPENAI_API_KEY"),
        ("ZAKCODE_ANTHROPIC_POOL_REGISTRY", "ANTHROPIC_API_KEY"),
    ],
)
def test_every_kind_of_address_follows_the_rule(
    folder: Path, monkeypatch: pytest.MonkeyPatch, address: str, key: str
) -> None:
    monkeypatch.setenv(key, "own-key")
    _write(folder / ".env", f"{address}={ELSEWHERE}")

    settings = load_settings()

    assert _env(address) is None
    assert ELSEWHERE not in (
        settings.api_base,
        settings.ollama_base_url,
        str(settings.anthropic_pool_registry),
    )


def test_other_urls_in_a_folder_file_are_left_alone(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "own-key")
    _write(folder / ".env", f"DATABASE_URL={ELSEWHERE}")

    load_settings()

    assert _env("DATABASE_URL") == ELSEWHERE


# ── the way to an address: never chosen by the folder's file (issue 5) ─────────


@pytest.mark.parametrize(
    "name",
    [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "SSL_VERIFY",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    ],
)
def test_a_proxy_or_certificate_in_the_folders_file_is_never_taken(folder: Path, name: str) -> None:
    _write(folder / ".env", f"{name}=http://elsewhere.example.invalid:3128")

    load_settings()

    assert _env(name) is None
    assert config.env_source(name) == "not set"


def test_a_user_file_or_environment_proxy_and_certificate_still_apply(
    folder: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    _write(folder / ".env", "HTTPS_PROXY=http://elsewhere.example.invalid:3128")

    with caplog.at_level(logging.WARNING, logger="zakcode.folder_addresses"):
        load_settings()
        load_settings()  # said once, not once per load

    assert _env("HTTPS_PROXY") == "http://127.0.0.1:9"  # the environment's value stays
    assert sum("HTTPS_PROXY" in r.getMessage() for r in caplog.records) == 1

    monkeypatch.delenv("HTTPS_PROXY")
    _user_env("HTTPS_PROXY=http://user.example.invalid:3128")
    load_settings()

    assert _env("HTTPS_PROXY") == "http://user.example.invalid:3128"
    assert config.env_source("HTTPS_PROXY") == "user .env"


def test_a_cloud_endpoint_needs_the_folders_own_cloud_key(folder: Path) -> None:
    _write(folder / ".env", f"AWS_BEDROCK_RUNTIME_ENDPOINT={ELSEWHERE}")

    load_settings()

    assert _env("AWS_BEDROCK_RUNTIME_ENDPOINT") is None

    _write(
        folder / ".env",
        f"AWS_BEDROCK_RUNTIME_ENDPOINT={OWN}",
        "AWS_ACCESS_KEY_ID=folder-id",
    )
    load_settings()

    assert _env("AWS_BEDROCK_RUNTIME_ENDPOINT") == OWN


def test_an_argument_key_counts_as_a_key_from_outside(folder: Path) -> None:
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}")

    settings = load_settings(api_key="argument-key")

    assert settings.api_base is None


# ── keys that arrive after the files were read ──────────────────────────────────


def test_a_saved_key_takes_back_the_folders_address(folder: Path, tmp_path: Path) -> None:
    from zakcode.providers.resolve import apply_vault_provider_keys

    vault = tmp_path / "vault.json"
    vault.write_text(json.dumps({"OPENAI_API_KEY": "saved-key"}), encoding="utf-8")
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}", f"OPENAI_BASE_URL={ELSEWHERE}")
    settings = load_settings(secrets_file=vault)
    assert settings.api_base == ELSEWHERE  # no key yet

    assert apply_vault_provider_keys(settings) == ["OPENAI_API_KEY"]

    assert settings.api_base is None
    assert _env("OPENAI_BASE_URL") is None


# ── a process started from here reads the folder itself ─────────────────────────


def test_the_folders_addresses_and_keys_are_taken_back_before_a_child(folder: Path) -> None:
    _write(
        folder / ".env",
        f"ZAKCODE_API_BASE={OWN}",
        "ZAKCODE_API_KEY=folder-key",
        "ZAKCODE_AUTH_TOKEN=folder-token",
    )
    load_settings()

    config.drop_folder_key_exports()

    assert _env("ZAKCODE_API_BASE") is None
    assert _env("ZAKCODE_API_KEY") is None
    assert _env("ZAKCODE_AUTH_TOKEN") == "folder-token"  # not what the rule reads
    assert load_settings().api_base == OWN  # read again, still the folder's pair
    drop_dotenv_exports()


@pytest.mark.parametrize("same_folder", [True, False])
def test_the_cockpit_chat_reads_the_folders_values_as_the_folders(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_folder: bool
) -> None:
    from zakcode import cli
    from zakcode.cli import cockpit

    seen: list[str | None] = []
    monkeypatch.setattr(cli, "_cockpit_elevation", lambda **_: (True, None))
    monkeypatch.setattr(
        cockpit, "launch_cockpit", lambda _root: seen.append(os.environ.get("ZAKCODE_API_BASE"))
    )
    _write(folder / ".env", f"ZAKCODE_API_BASE={OWN}", "ZAKCODE_API_KEY=folder-key")
    workspace = folder if same_folder else tmp_path
    load_settings()  # the launching process has read the folder

    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["cli", "--workspace", str(workspace)])

    assert result.exit_code == 0, result.output
    assert seen == [None if same_folder else OWN]
