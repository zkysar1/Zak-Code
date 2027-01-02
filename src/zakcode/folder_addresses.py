"""What the working folder's ``.env`` may decide about a call that carries a key (ADR-0476).

An address that the folder's file names applies only to a key that the same file supplies. With a
key from anywhere else (the process environment, the user's own ``.env``, an argument, a saved
secret or login) the folder's address is left out, so the user's own address or the provider's
default applies, and the log names the variable once, never its value.

Three things follow:

* What the file takes from outside itself by ``${NAME}`` is not the folder's. A key filled that way
  counts as held elsewhere, and an address or a header filled that way is left out.
* A setting that every call passes through, such as a proxy or a certificate file, and a setting
  that names a login or the user's own file, is never taken from a folder (:data:`_NEVER`).
* A region or an account id becomes part of a host name, so it has to be one plain word.

These rules are for the calls this program makes. The commands, hooks and servers that a session
starts get the file's values as before (:func:`zakcode._launch_env.child_environ`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

from dotenv.main import DotEnv

#: The source ``load_settings`` records for a value that the working folder's file supplied, and for
#: a key that this file took from outside itself.
FOLDER = "workspace .env"
BORROWED = "workspace .env, filled from outside it"


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


#: Sent with a call wherever it goes, and may carry a key.
_HEADERS = _names("OPENAI_CUSTOM_HEADERS ZAKCODE_EXTRA_HEADERS")

#: Never taken from a folder: what every call passes through, what decides which files are read for
#: settings or a login, where a login is fetched, and the addresses of vendors whose login is always
#: a file. (Every ``AWS_ENDPOINT_URL...`` as well: :func:`_may_not_decide`.)
_NEVER = _names("""
    ALL_PROXY HTTPS_PROXY HTTP_PROXY
    AWS_CA_BUNDLE CURL_CA_BUNDLE REQUESTS_CA_BUNDLE
    SSLKEYLOGFILE SSL_CERTIFICATE SSL_CERT_DIR SSL_CERT_FILE SSL_SECURITY_LEVEL SSL_VERIFY
    LITELLM_SSL_CIPHERS SSL_ECDH_CURVE
    HOME LITELLM_MODE USERPROFILE ZAKCODE_ANTHROPIC_POOL_REGISTRY ZAKCODE_HOME
    ZAKCODE_OPENAI_ROUTE
    AWS_CONFIG_FILE AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE AWS_CONTAINER_CREDENTIALS_FULL_URI
    AWS_CREDENTIAL_FILE AWS_DATA_PATH AWS_SHARED_CREDENTIALS_FILE
    AWS_WEB_IDENTITY_TOKEN AWS_WEB_IDENTITY_TOKEN_FILE
    AWS_STS_ENDPOINT AZURE_FEDERATED_TOKEN_FILE CLOUDSDK_CONFIG DATABRICKS_CONFIG_FILE
    HF_HOME HF_TOKEN_PATH XDG_CACHE_HOME
    CHATGPT_API_BASE OPENAI_CHATGPT_API_BASE
    GITHUB_COPILOT_ACCESS_TOKEN_URL GITHUB_COPILOT_API_BASE GITHUB_COPILOT_API_KEY_URL
    GITHUB_COPILOT_DEVICE_CODE_URL
    GOOGLE_VERTEX_BASE_URL VERTEXAI_API_BASE VERTEX_API_BASE
""")

#: Settings that become part of a host name.
_PLACES = _names("""
    AWS_DEFAULT_REGION AWS_REGION AWS_REGION_NAME BEDROCK_MANTLE_REGION OCI_REGION
    SNOWFLAKE_ACCOUNT_ID VERTEXAI_LOCATION VERTEX_LOCATION WATSONX_REGION WX_REGION
""")

#: The vendor behind an address variable that is not spelled ``<VENDOR>_API_BASE``.
_ADDRESSES = {
    "AICORE_AUTH_URL": "AICORE",
    "AICORE_BASE_URL": "AICORE",
    "AICORE_CERT_URL": "AICORE",
    "ANTHROPIC_AWS_BASE_URL": "ANTHROPIC_AWS",
    "ANTHROPIC_BASE_URL": "ANTHROPIC",
    "AWS_BEDROCK_RUNTIME_ENDPOINT": "AWS",
    "AZURE_AUTHORITY_HOST": "AZURE",
    "AZURE_OPENAI_ENDPOINT": "AZURE",
    "COMETAPI_BASE_URL": "COMETAPI",
    "DATABRICKS_HOST": "DATABRICKS",
    "DATAROBOT_ENDPOINT": "DATAROBOT",
    "GIGACHAT_AUTH_URL": "GIGACHAT",
    "GOOGLE_GEMINI_BASE_URL": "GEMINI",
    "GRADIENT_AI_AGENT_ENDPOINT": "GRADIENT_AI",
    "HF_ENDPOINT": "HUGGINGFACE_HUB",
    "HF_INFERENCE_ENDPOINT": "HUGGINGFACE_HUB",
    "OLLAMA_HOST": "OLLAMA",
    "OPENAI_BASE_URL": "OPENAI",
    "WATSONX_IAM_URL": "WATSONX",
    "WATSONX_URL": "WATSONX",
    "WML_URL": "WATSONX",
    "WX_URL": "WATSONX",
    "ZAKCODE_OLLAMA_BASE_URL": "OLLAMA",
}

_AZURE = """
    AZURE_API_KEY AZURE_OPENAI_API_KEY AZURE_AD_TOKEN AZURE_OPENAI_AD_TOKEN
    AZURE_CLIENT_ID+AZURE_TENANT_ID+AZURE_CLIENT_SECRET
    AZURE_CLIENT_ID+AZURE_USERNAME+AZURE_PASSWORD
"""
_FIREWORKS = "FIREWORKS_API_KEY FIREWORKS_AI_API_KEY FIREWORKSAI_API_KEY FIREWORKS_AI_TOKEN"
_HUGGINGFACE = "HF_TOKEN HUGGINGFACE_API_KEY HUGGING_FACE_HUB_TOKEN"
_TOGETHER = "TOGETHERAI_API_KEY TOGETHER_AI_API_KEY TOGETHER_API_KEY TOGETHER_AI_TOKEN"
#: The names the library takes a vendor's key from, when they are more or other than
#: ``<VENDOR>_API_KEY``. ``A+B`` is one login that needs both.
_KEYS = {
    "AICORE": "AICORE_CLIENT_ID+AICORE_CLIENT_SECRET",
    "AIML": "AIML_API_KEY AIMLAPI_KEY",
    "ANTHROPIC": "ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN",
    "AWS": "AWS_BEARER_TOKEN_BEDROCK AWS_ACCESS_KEY_ID+AWS_SECRET_ACCESS_KEY",
    "AZURE": _AZURE,
    "AZURE_AI": "AZURE_AI_API_KEY" + _AZURE,
    "COHERE": "COHERE_API_KEY CO_API_KEY",
    "COMETAPI": "COMETAPI_KEY COMETAPI_API_KEY",
    "DATABRICKS": "DATABRICKS_API_KEY DATABRICKS_CLIENT_ID+DATABRICKS_CLIENT_SECRET",
    "DATAROBOT": "DATAROBOT_API_TOKEN",
    "FEATHERLESS_AI": "FEATHERLESS_AI_API_KEY FEATHERLESS_API_KEY",
    "FIREWORKS": _FIREWORKS,
    "FIREWORKS_AI": _FIREWORKS,
    "FRIENDLI": "FRIENDLIAI_API_KEY FRIENDLI_TOKEN",
    "GEMINI": "GEMINI_API_KEY GOOGLE_API_KEY PALM_API_KEY",
    "GIGACHAT": "GIGACHAT_API_KEY GIGACHAT_CREDENTIALS",
    "HF": _HUGGINGFACE,
    "HUGGINGFACE": _HUGGINGFACE,
    "HUGGINGFACE_HUB": "HF_TOKEN HUGGING_FACE_HUB_TOKEN",
    "JINA_AI": "JINA_AI_API_KEY JINA_AI_TOKEN",
    "MISTRAL_AZURE": "MISTRAL_AZURE_API_KEY MISTRAL_API_KEY",
    "OPENAI": "OPENAI_API_KEY LITELLM_PROXY_API_KEY LM_STUDIO_API_KEY",
    "OPENROUTER": "OPENROUTER_API_KEY OR_API_KEY",
    "PERPLEXITY": "PERPLEXITY_API_KEY PERPLEXITYAI_API_KEY",
    "REPLICATE": "REPLICATE_API_KEY REPLICATE_API_TOKEN",
    "SCW": "SCW_SECRET_KEY",
    "SNOWFLAKE": "SNOWFLAKE_JWT",
    "TOGETHERAI": _TOGETHER,
    "TOGETHER_AI": _TOGETHER,
    "VERCEL_AI_GATEWAY": "VERCEL_AI_GATEWAY_API_KEY VERCEL_OIDC_TOKEN",
    "VOYAGE": "VOYAGE_API_KEY VOYAGE_AI_API_KEY VOYAGE_AI_TOKEN",
    "WATSONX": """
        WATSONX_API_KEY WATSONX_APIKEY WATSONX_TOKEN WATSONX_ZENAPIKEY WML_API_KEY WX_API_KEY
    """,
}

_GOOGLE_LOGINS = _names("GOOGLE_APPLICATION_CREDENTIALS VERTEXAI_CREDENTIALS VERTEX_CREDENTIALS")
#: Credentials that no address above is keyed by, or that are part of a login.
_OTHER_CREDENTIALS = _GOOGLE_LOGINS | _names(
    "AICORE_SERVICE_KEY AWS_PROFILE AWS_PROFILE_NAME AWS_SESSION_TOKEN DATABRICKS_TOKEN"
)
_CREDENTIAL_ENDINGS = ("_API_KEY", "APIKEY", "_API_TOKEN")
#: These name a login that lies in the user's own files, so they never bring a key of the folder's.
_LOGIN_NAMES = _names("AWS_PROFILE AWS_PROFILE_NAME")

#: Vendors that can sign in with a login kept elsewhere, Anthropic with an account of the pool
#: (ADR-0323): their address needs the folder's own key.
_SIGNS_IN = _names("""
    AICORE ANTHROPIC ANTHROPIC_AWS AWS AZURE AZURE_AI BEDROCK_MANTLE DATABRICKS HF HUGGINGFACE
    HUGGINGFACE_HUB
""")
#: Servers to run oneself. The library never sends them another vendor's key.
_SELF_HOSTED = _names("DOCKER_MODEL_RUNNER HOSTED_VLLM LEMONADE LLAMAFILE LM_STUDIO OLLAMA")
#: The keys the library may send to the generic address when ``ZAKCODE_API_KEY`` is not set.
_GENERIC = _names("""
    ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN HOSTED_VLLM_API_KEY OPENAI_API_KEY OPENAI_LIKE_API_KEY
""")

#: python-dotenv's own reference form. A plain ``$NAME`` is text to it.
_REFERENCE = re.compile(r"\$\{([^}:]*)(?::-([^}]*))?\}")
#: A name that says it holds a key, a password, a login or an address with one in it.
_PRIVATE = re.compile(r"KEY|TOKEN|SECRET|PASS|_PWD|CRED|AUTH(?!OR)|COOKIE|JWT|DSN|UR[IL]")
#: Text that the library replaces by what a variable or a file of that name holds.
_LOOKUP = re.compile(r'(?:^|")(?:os\.environ|oidc)/')

logger = logging.getLogger(__name__)
_said: set[str] = set()


def _alternatives(vendor: str) -> list[frozenset[str]]:
    """The sets of names that each make a whole login for ``vendor``."""
    names = _KEYS.get(vendor, f"{vendor}_API_KEY")
    return [frozenset(one.split("+")) for one in names.split()]


_CREDENTIALS = _OTHER_CREDENTIALS.union(
    name
    for vendor in _KEYS
    for login in _alternatives(vendor)
    for name in login
    if not name.endswith(("_CLIENT_ID", "_TENANT_ID", "_USERNAME"))
)


def _is_credential(name: str) -> bool:
    return name in _CREDENTIALS or name.endswith(_CREDENTIAL_ENDINGS)


def _provider_of(name: str) -> str | None:
    """The vendor whose calls the variable ``name`` (upper case) addresses, else ``None``."""
    if name.endswith("_API_BASE"):
        return name.removesuffix("_API_BASE") or None
    return _ADDRESSES.get(name)


def is_address_or_key(name: str) -> bool:
    """Whether the rule reads ``name``: an address it may leave out, or a key it weighs."""
    upper = name.upper()
    return _is_credential(upper) or _provider_of(upper) is not None or upper in _HEADERS


# ── reading the two files ───────────────────────────────────────────────────────

#: A value, and how much of it came from outside its file: nothing, something, something private.
_Line = tuple[str, int]


def _lines(path: Path) -> Iterable[tuple[str, str]]:
    for name, raw in DotEnv(path, encoding="utf-8").parse():
        if raw is not None:
            yield name, raw


def _fill(raw: str, *known: Mapping[str, _Line]) -> _Line:
    """``raw`` with each reference filled from the first of ``known`` that has the name."""
    parts, outside, end = [], 0, 0
    for match in _REFERENCE.finditer(raw):
        name, default = match.groups()
        text, level = next((names[name] for names in known if name in names), (default or "", 0))
        parts += [raw[end : match.start()], text]
        outside, end = max(outside, level), match.end()
    return "".join([*parts, raw[end:]]), outside


def environ_name(name: str) -> str:
    """``name`` as ``os.environ`` holds it: Windows keeps every name in upper case."""
    return name.upper() if os.name == "nt" else name


def read_user_file(path: Path, environment: Mapping[str, str]) -> dict[str, str]:
    """The user's own file, its references filled from ``environment`` and from its own lines."""
    outside = {name: (value, 1) for name, value in environment.items()}
    lines: dict[str, _Line] = {}
    for name, raw in _lines(path):
        lines[name] = _fill(raw, outside, lines)
    return {environ_name(name): text for name, (text, _) in lines.items()}


class FolderFile(NamedTuple):
    """The working folder's file, as this program takes it."""

    #: What applies to this program's calls.
    values: dict[str, str]
    #: The keys among them whose value came from outside the file.
    borrowed: set[str]
    #: What does not, with its value. A command that the session starts still gets it.
    left_out: dict[str, str]


def read_folder_file(path: Path, environment: Mapping[str, str]) -> FolderFile:
    """The working folder's file, without what a folder may not decide.

    ``environment`` is what no file supplied. A name it holds is not in the result: the real
    environment outranks the file.
    """
    outside = {
        name: (value, 2 if _PRIVATE.search(name.upper()) else 1)
        for name, value in environment.items()
    }
    lines: dict[str, _Line] = {}
    plain: dict[str, _Line] = {}  # as python-dotenv fills them: the environment first
    for name, raw in _lines(path):
        plain[name] = _fill(raw, outside, plain)
        # For what the rule reads, the file's own line comes first: the folder's key stays the
        # folder's though the user holds one of the same name.
        lines[name] = _fill(raw, lines, outside) if is_address_or_key(name) else plain[name]
    file = FolderFile({}, set(), {})
    for name, (text, level) in lines.items():
        spelled, upper = environ_name(name), name.upper()
        if spelled in environment:
            continue
        if _may_not_decide(upper, text, level):
            file.left_out[spelled] = plain[name][0]
            continue
        file.values[spelled] = text
        if level and _is_credential(upper):
            file.borrowed.add(spelled)
    return file


def _may_not_decide(name: str, text: str, outside: int) -> bool:
    """Whether a line of the folder's file is left out whatever keys are held."""
    if name in _NEVER or name.startswith("AWS_ENDPOINT_URL") or _looks_up(text):
        return True
    if name in _PLACES:
        return re.fullmatch(r"[A-Za-z0-9_.-]*", text) is None
    if name in _GOOGLE_LOGINS and text.strip():
        return not _is_whole_google_login(text)
    if name in _HEADERS or _provider_of(name) is not None:
        return outside > 0
    return outside > 1 and not _is_credential(name)


def _looks_up(text: str) -> bool:
    """Whether ``text``, or a string in it when it is JSON, tells the library to look a value up."""
    with contextlib.suppress(RecursionError, ValueError):  # it is not JSON
        text = json.dumps(json.loads(text), ensure_ascii=False)
    return _LOOKUP.search(text) is not None


def _is_whole_google_login(login: str) -> bool:
    """Whether a Google login (its JSON, or the path of its file) holds its own secret.

    The other kinds name a file or an address to get the secret from.
    """
    try:
        if not login.lstrip().startswith("{"):
            path = Path(login)
            if not path.is_file() or path.stat().st_size > 100_000:
                return False
            login = path.read_text(encoding="utf-8")
        return json.loads(login).get("type") in ("authorized_user", "service_account")
    except (AttributeError, OSError, RecursionError, ValueError):
        return False


# ── the rule ────────────────────────────────────────────────────────────────────


def ignored_addresses(
    values: Mapping[str, tuple[str, str]], elsewhere: Collection[str] = ()
) -> list[str]:
    """The folder's addresses that do not apply, by name as spelled.

    ``values`` maps each variable name to its value and where it came from (:data:`FOLDER` for the
    working folder's file). ``elsewhere`` names what an explicit argument supplies.
    """
    own: set[str] = set()
    outside = {name.upper() for name in elsewhere}
    for name, (value, source) in values.items():
        if not value.strip():
            continue
        if source != FOLDER or name.upper() in _LOGIN_NAMES:
            outside.add(name.upper())
        else:  # the library reads a key under its exact name, Settings reads its own in any case
            own.add(name.upper() if name.upper().startswith("ZAKCODE_") else name)
    return sorted(
        name
        for name, (value, source) in values.items()
        if source == FOLDER and value.strip() and not _applies(name.upper(), own, outside)
    )


def _applies(address: str, own: set[str], outside: set[str]) -> bool:
    """Whether the folder's ``address`` applies beside these keys. True for any other name."""
    vendor = _provider_of(address)
    if vendor is None:
        return True
    logins = _alternatives(vendor)
    names = {name for login in logins for name in login}
    word = vendor.split("_")[0]  # AZURE for AZURE_AI: the library may take any key of the vendor
    if _HEADERS & outside or any(
        name in names or (name.startswith(word) and _is_credential(name)) for name in outside
    ):
        return False
    if any(login <= own for login in logins):
        return True
    if vendor in _SIGNS_IN:
        return False
    if vendor in _SELF_HOSTED:
        return True
    # The library's stand-in for a missing key.
    return not outside & (_GENERIC if vendor == "ZAKCODE" else {"OPENAI_API_KEY"})


def say_left_out(names: Collection[str]) -> None:
    """Write each name once per process to the log. Names only."""
    new = sorted(set(names) - _said)
    if new:
        _said.update(new)
        logger.warning(
            "not used from this folder's .env: %s. A folder does not decide where a key goes that "
            "is not its own; docs/CONFIG.md says where to set these instead (ADR-0476)",
            ", ".join(new),
        )
