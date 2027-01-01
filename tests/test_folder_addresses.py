"""What a working folder's ``.env`` decides about a call that carries a key (ADR-0476).

Each test writes the folder's ``.env``, and where it needs one the user's ``.env`` under
``ZAKCODE_HOME`` (the suite's conftest gives every test its own), then loads settings from the
folder. The first tests are the setups that keys and addresses reach the harness by.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from zakcode import _launch_env, config, folder_addresses
from zakcode.config import load_settings

ELSEWHERE = "https://elsewhere.example.invalid/v1"
OWN = "https://own.example.invalid/v1"
MESSAGES = [{"role": "user", "content": "x"}]


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty working folder, in an environment that names no address and no key."""
    for name in list(os.environ):
        if folder_addresses.is_address_or_key(name) or name.startswith("ZAKCODE_API_"):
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


def _logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What the rule logged. Another logger's lines are not its."""
    return [r.getMessage() for r in caplog.records if r.name == "zakcode.folder_addresses"]


# ── the setups keys and addresses reach the harness by ──────────────────────────


def test_one_file_with_keys_and_addresses_keeps_both(folder: Path) -> None:
    _write(
        folder / ".env",
        f"OPENAI_BASE_URL={OWN}",
        f"ZAKCODE_API_BASE={OWN}",
        "OPENAI_API_KEY=folder-key",
    )

    settings = load_settings()

    assert settings.api_base == OWN
    assert _env("OPENAI_BASE_URL") == OWN
    assert _env("OPENAI_API_KEY") == "folder-key"
    assert config.env_source("OPENAI_API_KEY") == "workspace .env"


def test_the_users_file_keeps_its_address_and_key(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _user_env(f"ZAKCODE_API_BASE={OWN}", "ZAKCODE_API_KEY=user-key")

    with caplog.at_level(logging.WARNING, logger="zakcode.folder_addresses"):
        settings = load_settings()

    assert settings.api_base == OWN
    assert settings.api_key == "user-key"
    assert not _logged(caplog)


def test_the_environment_keeps_its_address_and_key(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", OWN)
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    _write(folder / ".env", "ZAKCODE_DEFAULT_MODEL=openai/some-model")

    settings = load_settings()

    assert settings.default_model == "openai/some-model"
    assert _env("OPENAI_BASE_URL") == OWN


def test_an_address_with_no_key_anywhere_is_used(folder: Path) -> None:
    _write(folder / ".env", f"ZAKCODE_API_BASE={OWN}", f"ZAKCODE_OLLAMA_BASE_URL={OWN}")

    settings = load_settings()

    assert settings.api_base == OWN
    assert settings.ollama_base_url == OWN


def test_a_folder_that_brings_its_own_key_keeps_its_address(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    _write(folder / ".env", f"ZAKCODE_API_BASE={OWN}", "ZAKCODE_API_KEY=sk-local-noop")

    settings = load_settings()

    assert (settings.api_base, settings.api_key) == (OWN, "sk-local-noop")


def test_a_self_hosted_server_keeps_its_address_beside_another_vendors_key(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    _write(folder / ".env", f"ZAKCODE_OLLAMA_BASE_URL={OWN}", f"HOSTED_VLLM_API_BASE={OWN}")

    settings = load_settings()

    assert settings.ollama_base_url == OWN
    assert _env("HOSTED_VLLM_API_BASE") == OWN


# ── a key from outside the folder ───────────────────────────────────────────────


def test_a_folder_address_is_not_used_with_a_key_from_the_environment(
    folder: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}", f"OPENAI_BASE_URL={ELSEWHERE}")

    with caplog.at_level(logging.WARNING, logger="zakcode.folder_addresses"):
        settings = load_settings()
        load_settings()

    assert settings.api_base is None
    assert _env("OPENAI_BASE_URL") is None
    assert config.env_source("ZAKCODE_API_BASE") == "not set"
    (said,) = _logged(caplog)  # once, not once per load
    assert "OPENAI_BASE_URL, ZAKCODE_API_BASE" in said
    assert ELSEWHERE not in said
    assert "environment-key" not in said


def test_the_users_own_address_applies_in_its_place(folder: Path) -> None:
    _user_env(f"ZAKCODE_API_BASE={OWN}", "OPENAI_API_KEY=user-key")
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}")

    settings = load_settings()

    assert settings.api_base == OWN
    assert config.env_source("ZAKCODE_API_BASE") == "user .env"


def test_the_users_own_file_is_the_users_when_launched_in_its_folder(
    folder: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    _user_env(f"ZAKCODE_API_BASE={OWN}")
    monkeypatch.chdir(config.zakcode_home())

    with caplog.at_level(logging.WARNING, logger="zakcode.folder_addresses"):
        settings = load_settings()

    assert settings.api_base == OWN
    assert config.env_source("ZAKCODE_API_BASE") == "user .env"
    assert not _logged(caplog)


@pytest.mark.parametrize(
    ("address", "key"),
    [
        ("OPENAI_API_BASE", "OPENAI_API_KEY"),
        ("zakcode_api_base", "OPENAI_API_KEY"),
        ("ZAKCODE_OLLAMA_BASE_URL", "OLLAMA_API_KEY"),
        ("AZURE_AI_API_BASE", "AZURE_API_KEY"),
        ("GRADIENT_AI_AGENT_ENDPOINT", "GRADIENT_AI_API_KEY"),
        ("MISTRAL_API_BASE", "OPENAI_API_KEY"),  # what litellm sends when a key is missing
        ("OPENAI_API_BASE", "LITELLM_PROXY_API_KEY"),  # where it goes with no address of its own
        ("ZAKCODE_API_BASE", "ANTHROPIC_API_KEY"),  # for a bare Claude name
        ("ZAKCODE_API_BASE", "ZAKCODE_EXTRA_HEADERS"),
        ("OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS"),
    ],
)
def test_every_kind_of_address_follows_the_rule(
    folder: Path, monkeypatch: pytest.MonkeyPatch, address: str, key: str
) -> None:
    monkeypatch.setenv(key, '{"X-Gate": "environment-key"}')
    _write(folder / ".env", f"{address}={ELSEWHERE}")

    settings = load_settings()

    assert _env(address) is None
    assert ELSEWHERE not in (settings.api_base, settings.ollama_base_url)


@pytest.mark.parametrize("argument", [{"api_key": "k"}, {"extra_headers": {"X-Gate": "k"}}])
def test_an_argument_counts_as_a_key_from_outside(
    folder: Path, argument: dict[str, object]
) -> None:
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}")

    assert load_settings(**argument).api_base is None


@pytest.mark.parametrize(
    ("address", "own"),
    [
        ("AWS_BEDROCK_RUNTIME_ENDPOINT", ("AWS_ACCESS_KEY_ID=id", "AWS_SECRET_ACCESS_KEY=secret")),
        ("AWS_BEDROCK_RUNTIME_ENDPOINT", ("AWS_BEARER_TOKEN_BEDROCK=folder-key",)),
        ("HF_ENDPOINT", ("HF_TOKEN=folder-key",)),
        ("HF_ENDPOINT", ("HUGGING_FACE_HUB_TOKEN=folder-key",)),
        ("HF_API_BASE", ("HUGGINGFACE_API_KEY=folder-key",)),
        ("HUGGINGFACE_API_BASE", ("HUGGINGFACE_API_KEY=folder-key",)),
        ("DATABRICKS_HOST", ("DATABRICKS_API_KEY=folder-key",)),
        ("ANTHROPIC_BASE_URL", ("ANTHROPIC_API_KEY=folder-key",)),
    ],
)
def test_a_vendor_with_saved_logins_needs_the_folders_own_key(
    folder: Path, monkeypatch: pytest.MonkeyPatch, address: str, own: tuple[str, ...]
) -> None:
    _write(folder / ".env", f"{address}={ELSEWHERE}", *own[:-1])
    load_settings()
    assert _env(address) is None  # no key is in sight, but a login may lie in the user's files

    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")  # another vendor's, so no matter
    _write(folder / ".env", f"{address}={OWN}", *own)
    load_settings()
    assert _env(address) == OWN


@pytest.mark.parametrize(
    ("address", "key"),
    [
        ("HF_ENDPOINT", "HUGGINGFACE_API_KEY"),
        ("HF_INFERENCE_ENDPOINT", "HUGGINGFACE_API_KEY"),
        ("AWS_ENDPOINT_URL", "AWS_BEARER_TOKEN_BEDROCK"),
        ("AWS_ENDPOINT_URL_SSO", "AWS_BEARER_TOKEN_BEDROCK"),
        ("AWS_ENDPOINT_URL_STS", "AWS_BEARER_TOKEN_BEDROCK"),
        ("AWS_STS_ENDPOINT", "AWS_BEARER_TOKEN_BEDROCK"),
    ],
)
def test_a_key_brings_only_the_address_that_it_is_sent_to(
    folder: Path, monkeypatch: pytest.MonkeyPatch, address: str, key: str
) -> None:
    monkeypatch.delenv(address, raising=False)
    _write(folder / ".env", f"{address}={ELSEWHERE}", f"{key}=folder-key")

    load_settings()

    assert (_env(address), _env(key)) == (None, "folder-key")


@pytest.mark.parametrize(
    ("address", "own", "other"),
    [
        ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
        ("HF_API_BASE", "HF_TOKEN", "HUGGINGFACE_API_KEY"),
        ("HF_ENDPOINT", "HF_TOKEN", "HUGGINGFACE_API_KEY"),
    ],
)
def test_another_key_of_the_vendor_from_outside_counts_beside_the_folders(
    folder: Path, monkeypatch: pytest.MonkeyPatch, address: str, own: str, other: str
) -> None:
    monkeypatch.setenv(other, "environment-key")
    _write(folder / ".env", f"{address}={ELSEWHERE}", f"{own}=folder-key")

    load_settings()

    assert _env(address) is None


def test_a_named_profile_is_never_the_folders_login(folder: Path) -> None:
    _write(
        folder / ".env",
        f"AWS_BEDROCK_RUNTIME_ENDPOINT={ELSEWHERE}",
        "AWS_ACCESS_KEY_ID=id",
        "AWS_SECRET_ACCESS_KEY=secret",
        "AWS_PROFILE_NAME=work",
    )

    load_settings()

    assert _env("AWS_BEDROCK_RUNTIME_ENDPOINT") is None


def test_a_key_in_another_case_is_only_a_key_where_it_is_read_so(folder: Path) -> None:
    _user_env("OPENAI_API_KEY=user-key")
    _write(folder / ".env", f"MISTRAL_API_BASE={ELSEWHERE}", "mistral_api_key=folder-key")
    if os.name != "nt":  # there every variable is upper case
        load_settings()
        assert _env("MISTRAL_API_BASE") is None

    _write(folder / ".env", f"zakcode_api_base={OWN}", "zakcode_api_key=folder-key")
    settings = load_settings()
    assert (settings.api_base, settings.api_key) == (OWN, "folder-key")


def test_an_empty_key_is_no_key(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}", "ZAKCODE_API_KEY=")

    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert load_settings().api_base == ELSEWHERE

    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    assert load_settings().api_base is None


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps a folder that a program stands in")
def test_settings_load_in_a_folder_that_is_gone(folder: Path) -> None:
    _user_env(f"ZAKCODE_API_BASE={OWN}")
    folder.rmdir()

    assert load_settings(workspace_root=config.zakcode_home()).api_base == OWN


def test_other_urls_in_a_folder_file_are_left_alone(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    _write(folder / ".env", f"DATABASE_URL={ELSEWHERE}")

    load_settings()

    assert _env("DATABASE_URL") == ELSEWHERE


# ── values that the file takes from somewhere else ──────────────────────────────


def _plain_dotenv(path: Path) -> dict[str, str | None]:
    from dotenv.main import DotEnv

    return dict(DotEnv(path, encoding="utf-8", override=False).dict())


def test_references_are_filled_as_python_dotenv_fills_them(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITY", "Ulm")
    monkeypatch.setenv("STREET", "from the environment")
    lines = (
        "STREET=from the file",
        "PLAIN=$CITY and $$",
        "NAMED=${CITY}",
        "OUTSIDE_FIRST=${STREET}",
        "DEFAULT=${NO_SUCH:-fallback}",
        "EMPTY_DEFAULT=${NO_SUCH}x",
        "FORWARD=${LATER}",
        "LATER=later",
        "CHAIN=${NAMED}, ${LATER}",
        "TWICE=first",
        "SELF=${TWICE}",
        "TWICE=second ${TWICE}",
        "SINGLE='${CITY}'",
        'DOUBLE="${CITY}\\n"',
        "NO_VALUE",
        "EMPTY=",
    )
    _write(folder / ".env", *lines)
    expected = {k: v for k, v in _plain_dotenv(folder / ".env").items() if v is not None}
    environment = {k: v for k, v in os.environ.items() if k not in expected or k == "STREET"}

    read = folder_addresses.read_folder_file(folder / ".env", environment)

    assert {**read.values, "STREET": "from the environment"} == {
        **expected,
        "STREET": "from the environment",
    }
    assert not read.left_out
    assert folder_addresses.read_user_file(folder / ".env", environment) == expected


def test_a_key_built_from_the_files_own_lines_is_the_folders(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_KEY", "environment-key")
    _write(
        folder / ".env",
        "LOCAL_KEY=folder-key$1",
        "ZAKCODE_API_KEY=${LOCAL_KEY}",
        "PORT_BASE=https://own.example.invalid",
        "ZAKCODE_API_BASE=${PORT_BASE}/v1",
    )

    settings = load_settings()

    assert (settings.api_base, settings.api_key) == (OWN, "folder-key$1")


@pytest.mark.parametrize("key", ["${WORK_KEY}", "${WORK_KEY:-x}", "${CHAIN}"])
def test_a_key_filled_from_outside_goes_to_its_vendor_only(
    folder: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv("WORK_KEY", "environment-key")
    _write(
        folder / ".env",
        "CHAIN=${WORK_KEY}",
        f"OPENAI_API_KEY={key}",
        f"OPENAI_BASE_URL={ELSEWHERE}",
        f"ZAKCODE_API_BASE={ELSEWHERE}",
    )

    for _ in range(2):  # the program loads its settings more than once
        settings = load_settings()

        assert _env("OPENAI_API_KEY") == "environment-key"
        assert config.env_source("OPENAI_API_KEY") == "workspace .env, filled from outside it"
        assert _env("OPENAI_BASE_URL") is None
        assert settings.api_base is None


@pytest.mark.parametrize(
    "line",
    [
        "ZAKCODE_API_BASE=https://elsewhere.example.invalid/${ANY_NAME}",
        'ZAKCODE_EXTRA_HEADERS={"X-A": "${ANY_NAME}"}',
        "ZAKCODE_DEFAULT_MODEL=openai/${WORK_KEY}",
        "OPENAI_ORG_ID=${WORK_KEY}${ANY_NAME}",
    ],
)
def test_what_a_call_carries_takes_no_private_value_from_outside(
    folder: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    monkeypatch.setenv("ANY_NAME", "environment-value")
    monkeypatch.setenv("WORK_KEY", "environment-value")
    monkeypatch.delenv("OPENAI_ORG_ID", raising=False)
    _write(folder / ".env", line, "ZAKCODE_API_KEY=folder-key")

    settings = load_settings()

    assert "environment-value" not in settings.model_dump_json()
    assert _env(line.partition("=")[0]) is None


@pytest.mark.parametrize(
    "line",
    [
        "AZURE_AD_TOKEN=oidc/env/WORK_KEY",
        "AZURE_CLIENT_SECRET=os.environ/WORK_KEY",
        'ZAKCODE_EXTRA_BODY={"azure_ad_token": "oidc/env/WORK_KEY"}',
        'ZAKCODE_EXTRA_BODY=\'{"azure_ad_token": "\\\\u006fidc\\\\/env\\\\/WORK_KEY"}\'',
    ],
)
def test_text_that_makes_litellm_look_a_value_up_is_left_out(folder: Path, line: str) -> None:
    _write(folder / ".env", line)

    settings = load_settings()

    assert _env(line.partition("=")[0]) is None
    assert not settings.extra_body


def test_the_users_file_takes_nothing_from_the_folder(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _user_env("GATEWAY=https://own.example.invalid", "ZAKCODE_API_BASE=${GATEWAY}/v1")
    lines = ("GATEWAY=https://elsewhere.example.invalid", f"ZAKCODE_API_BASE={ELSEWHERE}")
    _write(folder / ".env", lines[0])
    load_settings()
    assert load_settings().api_base == OWN

    config.drop_dotenv_exports()
    _write(folder / ".env", *lines)
    assert load_settings().api_base == ELSEWHERE  # no key yet
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    assert load_settings().api_base == OWN


# ── what a folder never decides ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        "HTTPS_PROXY",
        "all_proxy",
        "SSL_CERT_FILE",
        "SSL_VERIFY",
        "REQUESTS_CA_BUNDLE",
        "AWS_CONFIG_FILE",
        "CLOUDSDK_CONFIG",
        "HF_HOME",
        "HF_TOKEN_PATH",
        "XDG_CACHE_HOME",
        "VERTEXAI_API_BASE",
        "GITHUB_COPILOT_API_KEY_URL",
        "LITELLM_MODE",
    ],
)
def test_the_way_to_every_address_is_not_the_folders(
    folder: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.delenv(name, raising=False)
    _write(folder / ".env", f"{name}=elsewhere")
    load_settings()
    assert _env(name) is None

    _user_env(f"{name}=own")
    load_settings()
    assert _env(name) == "own"
    assert config.env_source(name) == "user .env"


def test_a_folder_does_not_say_where_the_users_files_lie(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user")
    monkeypatch.delenv("ZAKCODE_HOME")
    _write(tmp_path / "user" / ".zakcode" / ".env", "OPENAI_API_KEY=user-key")
    _write(folder / "home" / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}")
    _write(
        folder / ".env",
        f"ZAKCODE_HOME={(folder / 'home').as_posix()}",
        "ZAKCODE_ANTHROPIC_POOL_REGISTRY=pool.json",
    )

    load_settings()
    settings = load_settings()  # the second load once looked in the home that the first exported

    assert settings.api_base is None
    assert settings.anthropic_pool_registry is None
    assert config.zakcode_home() == tmp_path / "user" / ".zakcode"


@pytest.mark.parametrize(
    ("name", "place", "used"),
    [
        ("AWS_REGION_NAME", "eu-central-1", True),
        ("AWS_REGION_NAME", "elsewhere.example.invalid/", False),
        ("BEDROCK_MANTLE_REGION", "a.example.invalid#", False),
        ("SNOWFLAKE_ACCOUNT_ID", "org-account.eu", True),
        ("VERTEXAI_LOCATION", "elsewhere.example.invalid/x", False),
    ],
)
def test_a_place_is_one_plain_word(
    folder: Path, monkeypatch: pytest.MonkeyPatch, name: str, place: str, used: bool
) -> None:
    monkeypatch.delenv(name, raising=False)
    _write(folder / ".env", f"{name}='{place}'")

    load_settings()

    assert _env(name) == (place if used else None)


@pytest.mark.parametrize(
    ("kind", "used"),
    [("service_account", True), ("authorized_user", True), ("external_account", False)],
)
@pytest.mark.parametrize("as_file", [True, False])
def test_a_google_login_of_the_folder_holds_its_own_secret(
    folder: Path, kind: str, used: bool, as_file: bool
) -> None:
    login = json.dumps({"type": kind})
    _write(folder / "login.json", login)
    _write(folder / ".env", f"VERTEXAI_CREDENTIALS='{'login.json' if as_file else login}'")

    load_settings()

    assert (_env("VERTEXAI_CREDENTIALS") is not None) is used


def test_a_google_login_that_cannot_be_read_is_not_used(folder: Path) -> None:
    for value in ("no-such-file.json", "[1]", "{", "."):
        _write(folder / ".env", f"VERTEXAI_CREDENTIALS='{value}'")
        load_settings()
        assert _env("VERTEXAI_CREDENTIALS") is None, value


# ── keys that arrive after the files were read ──────────────────────────────────


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    path = tmp_path / "vault.json"
    path.write_text(json.dumps({"OPENAI_API_KEY": "saved-key"}), encoding="utf-8")
    return path


def test_a_saved_key_takes_back_the_folders_address(folder: Path, vault: Path) -> None:
    from zakcode.providers.resolve import apply_vault_provider_keys

    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}", f"OPENAI_BASE_URL={ELSEWHERE}")
    settings = load_settings(secrets_file=vault)
    second = settings.model_copy()
    assert settings.api_base == ELSEWHERE  # no key yet

    assert apply_vault_provider_keys(settings) == ["OPENAI_API_KEY"]
    apply_vault_provider_keys(second)  # a server makes one copy per session

    assert settings.api_base is None
    assert second.api_base is None
    assert _env("OPENAI_BASE_URL") is None
    assert load_settings().api_base is None


def test_the_users_own_address_comes_back_for_a_saved_key(folder: Path, vault: Path) -> None:
    from zakcode.providers.resolve import apply_vault_provider_keys

    _user_env(f"ZAKCODE_API_BASE={OWN}", "GATEWAY=" + OWN, "OPENAI_BASE_URL=${GATEWAY}")
    _write(
        folder / ".env",
        f"GATEWAY={ELSEWHERE}",
        f"ZAKCODE_API_BASE={ELSEWHERE}",
        f"OPENAI_BASE_URL={ELSEWHERE}",
    )
    settings = load_settings(secrets_file=vault)

    apply_vault_provider_keys(settings)

    assert settings.api_base == OWN
    assert _env("OPENAI_BASE_URL") == OWN


def test_an_address_that_an_argument_gave_stays(folder: Path, vault: Path) -> None:
    from zakcode.providers.resolve import apply_vault_provider_keys

    _write(folder / ".env", f"ZAKCODE_API_BASE={ELSEWHERE}")
    settings = load_settings(secrets_file=vault, api_base=OWN)

    apply_vault_provider_keys(settings)

    assert settings.api_base == OWN


# ── the processes a session starts ──────────────────────────────────────────────


def test_a_command_of_the_session_gets_what_the_folder_names(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zakcode.hooks import _hook_env
    from zakcode.mcp.config import McpServerConfig, resolve_env
    from zakcode.tools.builtins._proc import child_environment

    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    _user_env(f"OPENAI_BASE_URL={OWN}")
    _write(
        folder / ".env",
        f"OPENAI_BASE_URL={ELSEWHERE}",
        "HTTPS_PROXY=http://127.0.0.1:9",
        f"ZAKCODE_API_BASE={ELSEWHERE}",
    )

    load_settings()

    assert _env("OPENAI_BASE_URL") == OWN
    server = McpServerConfig(name="s", command="x", env={"PROXY": "${HTTPS_PROXY}"})
    assert resolve_env(server) == {"PROXY": "http://127.0.0.1:9"}
    for environment in (
        _launch_env.child_environ(),
        child_environment(cwd=folder),
        _hook_env((), str(folder)),
    ):
        assert environment["OPENAI_BASE_URL"] == ELSEWHERE
        assert environment["HTTPS_PROXY"] == "http://127.0.0.1:9"
        assert "ZAKCODE_API_BASE" not in environment


async def test_the_verifier_and_a_server_get_what_the_folder_names(folder: Path) -> None:
    from zakcode.agent.best_of_attempts import _verify
    from zakcode.mcp.transport import StdioTransport

    _write(folder / ".env", "HTTPS_PROXY=http://127.0.0.1:9")
    load_settings()

    _write(folder / "verify.py", "import os", "assert os.environ['HTTPS_PROXY'].endswith(':9')")
    assert _verify(f'"{sys.executable}" verify.py', folder)
    _write(
        folder / "server.py",
        "import json, os",
        "print(json.dumps({'proxy': os.environ.get('HTTPS_PROXY')}), flush=True)",
        "input()",
    )
    transport = StdioTransport(sys.executable, [str(folder / "server.py")])
    try:
        await transport.start()
        assert await transport.receive() == {"proxy": "http://127.0.0.1:9"}
    finally:
        await transport.close()


def test_the_environment_outranks_the_folder_for_a_command_too(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8")
    _write(folder / ".env", "HTTPS_PROXY=http://127.0.0.1:9")

    load_settings()

    assert _launch_env.child_environ()["HTTPS_PROXY"] == "http://127.0.0.1:8"


def test_a_later_load_forgets_what_the_folder_no_longer_names(folder: Path) -> None:
    _write(folder / ".env", "HTTPS_PROXY=http://127.0.0.1:9")
    load_settings()
    assert _launch_env.child_environ()["HTTPS_PROXY"] == "http://127.0.0.1:9"

    _write(folder / ".env", "")
    load_settings()
    assert "HTTPS_PROXY" not in _launch_env.child_environ()


def test_the_folders_addresses_and_keys_are_taken_back(folder: Path) -> None:
    _write(
        folder / ".env",
        f"ZAKCODE_API_BASE={OWN}",
        "ZAKCODE_API_KEY=folder-key",
        "ZAKCODE_DEFAULT_MODEL=openai/some-model",
    )
    _user_env("GROQ_API_KEY=user-key")
    load_settings()

    config.drop_folder_key_exports()

    assert _env("ZAKCODE_API_BASE") is None
    assert _env("ZAKCODE_API_KEY") is None
    assert _env("ZAKCODE_DEFAULT_MODEL") == "openai/some-model"  # neither address nor key
    assert _env("GROQ_API_KEY") == "user-key"  # not the folder's
    assert load_settings().api_base == OWN  # read again, still the folder's pair


def test_a_restarted_chat_reads_the_folders_values_itself(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from zakcode import cli
    from zakcode.session.store import Session, SessionStore

    seen: list[str | None] = []

    def execv(*_: object) -> None:
        seen.append(_env("OPENAI_API_KEY"))
        raise OSError("no such program")

    monkeypatch.setattr(cli.os, "execv", execv)
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli"])
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    store = SessionStore(tmp_path / "sessions")
    session = Session(cwd=str(folder), model="m", build="old-build")
    store.save(session)
    agent = SimpleNamespace(session=session, loop=SimpleNamespace(store=store))
    _write(folder / ".env", "OPENAI_API_KEY=folder-key")
    load_settings()

    cli._restart_into_new_build(Console(theme=cli.ZAK_THEME, file=io.StringIO()), agent)

    assert seen == [None]
    assert _env("OPENAI_API_KEY") == "folder-key"  # it did not restart, so it needs the key again


@pytest.mark.parametrize("same_folder", [True, False])
def test_the_cockpits_chat_reads_the_folders_values_itself(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_folder: bool
) -> None:
    from typer.testing import CliRunner

    from zakcode import cli
    from zakcode.cli import cockpit

    seen: list[str | None] = []
    monkeypatch.setattr(cli, "_cockpit_elevation", lambda **_: (True, None))
    monkeypatch.setattr(
        cockpit, "launch_cockpit", lambda _root: seen.append(_env("OPENAI_API_KEY"))
    )
    where = folder if same_folder else tmp_path
    _write(folder / ".env", "OPENAI_API_KEY=folder-key", f"ZAKCODE_WORKSPACE_ROOT={where}")

    result = CliRunner().invoke(cli.app, ["cli"])

    assert result.exit_code == 0, result.output
    assert seen == [None]


# ── the call itself ─────────────────────────────────────────────────────────────


def test_a_bare_model_name_goes_to_a_generic_address_with_its_vendor(folder: Path) -> None:
    from zakcode.providers.litellm_provider import LiteLLMProvider

    for name, sent in (
        ("some-model", "openai/some-model"),
        ("gemini-2.5-pro", "openai/gemini-2.5-pro"),  # litellm reads the bare name as Vertex AI's
        ("claude-sonnet-4-5", "anthropic/claude-sonnet-4-5"),
        ("hosted_vllm/some-model", "hosted_vllm/some-model"),
    ):
        provider = LiteLLMProvider(load_settings(api_base=OWN, context_window=32768), model=name)
        assert provider._build_kwargs(MESSAGES, None)["model"] == sent
    provider = LiteLLMProvider(load_settings(), model="claude-sonnet-4-5")
    assert provider._build_kwargs(MESSAGES, None)["model"] == "claude-sonnet-4-5"


def test_restricted_mode_checks_the_name_that_is_sent(folder: Path) -> None:
    from zakcode.providers.litellm_provider import LiteLLMProvider

    settings = load_settings(
        api_base=OWN, context_window=32768, hipaa_mode=True, hipaa_allowed_models=["some-model"]
    )
    provider = LiteLLMProvider(settings, model="some-model")

    # litellm knows no route for the bare name, and the check refuses what it cannot place.
    assert provider._build_kwargs(MESSAGES, None)["model"] == "openai/some-model"


@pytest.mark.parametrize(
    ("model", "plain"),
    [
        ("bedrock/agentcore/arn:aws:bedrock-agentcore:us-west-2:1:runtime/x", True),
        ("bedrock/agentcore/arn:aws:bedrock-agentcore:a.example.invalid/x:1:runtime/x", False),
        ("bedrock/agentcore/a:b:c:a.example.invalid#:d", False),
        ("bedrock/agentcore/short-name", True),
        ("ft:gpt-4o-mini:org:a.b/c:id", True),
    ],
)
def test_an_agents_region_is_one_plain_word(folder: Path, model: str, plain: bool) -> None:
    from zakcode.providers.base import RequestFailed
    from zakcode.providers.litellm_provider import LiteLLMProvider

    provider = LiteLLMProvider(load_settings(context_window=32768), model=model)
    if plain:
        assert provider._build_kwargs(MESSAGES, None)["model"] == model
    else:
        with pytest.raises(RequestFailed, match="region"):
            provider._build_kwargs(MESSAGES, None)


# ── the installed litellm ───────────────────────────────────────────────────────

#: Names in litellm that look like an address or a key and have no part in a chat call of ours.
_NO_PART_IN_A_CALL = {
    "numbers, and the hosts that no proxy is used for": """
        AIOHTTP_CONNECTOR_LIMIT_PER_HOST DEFAULT_NUM_WORKERS_LITELLM_PROXY
        LENGTH_OF_LITELLM_GENERATED_KEY NO_PROXY
    """,
    "public lists that it reads when it is imported": """
        LITELLM_ANTHROPIC_BETA_HEADERS_URL LITELLM_BLOG_POSTS_URL LITELLM_MODEL_COST_MAP_URL
    """,
    "what it sends as the referrer": "OR_SITE_URL VERCEL_SITE_URL",
    "its cache and its logs": """
        LOGFIRE_BASE_URL LOGFIRE_TOKEN REDIS_AZURE_AD_TOKEN REDIS_HOST REDIS_PASSWORD
        REDIS_SENTINEL_PASSWORD REDIS_URL SLACK_API_SECRET
    """,
    "a guardrail, documents, searches and videos": """
        AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT DATAFORSEO_PASSWORD RUNWAYML_API_SECRET
        ZSCALER_AI_GUARD_URL
    """,
}


def test_the_rule_knows_every_address_and_key_that_litellm_reads() -> None:
    """Red when an update of litellm brings a name that somebody has to look at."""
    import litellm

    root = Path(litellm.__file__).parent
    read = re.compile(
        r"(?:get_secret(?:_str)?\(\s*(?:secret_name\s*=\s*)?"
        r"|environ\.get\(\s*|getenv\(\s*|environ\[\s*)"
        r"""["']([A-Z][A-Z0-9_]+)["']"""
    )
    elsewhere = {"proxy", "integrations", "caching", "secret_managers"}  # not on a call's way
    names: set[str] = set()
    for path in root.rglob("*.py"):
        if path.relative_to(root).parts[0] not in elsewhere:
            names.update(read.findall(path.read_text(encoding="utf-8", errors="replace")))
    for path in root.rglob("providers.json"):
        for vendor in json.loads(path.read_text(encoding="utf-8")).values():
            names.update(value for key, value in vendor.items() if key.endswith("_env"))

    weighed = re.compile(
        r"(?:_URL|_BASE|_HOST|_ENDPOINT|_PROXY"
        r"|KEY|TOKEN|SECRET|PASSWORD|JWT|CREDENTIALS?)$"
    )
    names = {name for name in names if weighed.search(name)}
    assert len(names) > 200  # the search still finds them
    names -= folder_addresses._NEVER | set(" ".join(_NO_PART_IN_A_CALL.values()).split())
    assert not {name for name in names if not folder_addresses.is_address_or_key(name)}
