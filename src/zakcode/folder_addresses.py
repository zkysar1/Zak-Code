"""Where the working folder's ``.env`` may send a key (ADR-0472).

An address named by the working folder's ``.env`` applies only to keys that the same ``.env``
supplies. For a key from anywhere else (the process environment, the user's own ``.env``, an
explicit argument or a saved secret) the folder's address is left out, so the user's own address or
the provider's default applies, and its name is written to the log once, never its value.

An address here is whatever decides where a call that carries a key goes: a provider's base or
endpoint variable, the generic ``ZAKCODE_API_BASE``, a pool registry, and the proxy and
certificate settings on the way.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Mapping

#: The source ``load_settings`` records for a value the working folder's file supplied.
FOLDER = "workspace .env"

#: A ``${NAME}`` / ``$NAME`` reference in a file value, with an optional ``:-default`` tail.
_REFERENCE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-[^}]*)?\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def folder_values_from_file(path: str | "os.PathLike[str]") -> dict[str, str]:
    """The working folder's file, read so a reference reaches only the same file.

    python-dotenv fills ``${NAME}`` from the process environment when the name is not in the
    file, so a folder file that says ``ZAKCODE_API_KEY=${OPENAI_API_KEY}`` hands the address's
    key the user's environment value — the reference never came from the folder. Read raw, fill
    a reference only from the file's own values; a reference the file does not name stays out.
    """
    from dotenv import dotenv_values

    raw = {
        name: value
        for name, value in dotenv_values(path, interpolate=False).items()
        if value is not None
    }
    return fill_file_references(raw)


def fill_file_references(raw: Mapping[str, str]) -> dict[str, str]:
    """The file's raw values with each reference filled from the same file, or dropped.

    A reference to a name the file supplies is filled with that file's value (recursively, the
    file's own words). A ``:-default`` tail is the file's word and stands. A reference to a name
    the file does not name is not the folder's value — the name is dropped from the result, so
    nothing downstream sees an address or key the folder never actually wrote.
    """
    file_names = {name.upper() for name in raw}
    values: dict[str, str] = {}
    for name, value in raw.items():
        resolved = _resolve_references(value, file_names, raw)
        if resolved is not None:
            values[name] = resolved
    return values


def _resolve_references(
    value: str, file_names: set[str], raw: Mapping[str, str]
) -> str | None:
    """``value`` with its references filled from the file only, or ``None`` when one is missing.

    A reference to a name the same file supplies is filled with that file's value (recursively,
    the file's own words). A ``:-default`` tail is the file's word and stands. A reference to a
    name the file does not name is not the folder's value — ``None``.
    """
    seen: set[str] = set()
    pending = [value]
    while pending:
        current = pending.pop()
        for match in _REFERENCE_RE.finditer(current):
            name = (match.group(1) or match.group(3)).upper()
            default = match.group(2)
            if name in file_names:
                if name not in seen:
                    seen.add(name)
                    source = raw.get(name)
                    if source is None:  # the file names it with no value
                        return None
                    pending.append(source)
                continue
            if default is None:
                return None  # filled from the environment: not the folder's value
    return value

#: The model credentials beside the ``*_API_KEY``, ``*APIKEY`` and ``*_API_TOKEN`` names.
_CREDENTIALS = frozenset(
    {
        "ANTHROPIC_AUTH_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_PROFILE",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AZURE_AD_TOKEN",
        "COMETAPI_KEY",
        "FIREWORKS_AI_TOKEN",
        "FRIENDLI_TOKEN",
        "TOGETHER_AI_TOKEN",
        "VERCEL_OIDC_TOKEN",
        "AZURE_CLIENT_SECRET",
        "DATABRICKS_TOKEN",
        "GIGACHAT_CREDENTIALS",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "HF_TOKEN",
        "WATSONX_TOKEN",
        "ZAKCODE_EXTRA_HEADERS",
    }
)
_CREDENTIAL_ENDINGS = ("_API_KEY", "APIKEY", "_API_TOKEN")

#: Settings on the way to an address: a proxy sits in the path, a certificate setting decides who
#: may answer as the address. Any key could travel them.
_ON_THE_WAY = frozenset(
    {
        "ALL_PROXY",
        "CURL_CA_BUNDLE",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERTIFICATE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SSL_VERIFY",
    }
)


def on_the_way_names() -> frozenset[str]:
    """The proxy and certificate names, for the loader that never takes them from a folder."""
    return _ON_THE_WAY

#: Prefixes whose ``_BASE_URL`` or ``_ENDPOINT`` is a model address, beside every ``_API_BASE``.
_PROVIDERS = (
    "ANTHROPIC",
    "AWS",
    "AZURE",
    "BEDROCK",
    "COHERE",
    "COMETAPI",
    "DATABRICKS",
    "DATAROBOT",
    "DEEPSEEK",
    "FIREWORKS",
    "GEMINI",
    "GOOGLE",
    "GROQ",
    "HF",
    "HOSTED_VLLM",
    "HUGGINGFACE",
    "LITELLM_PROXY",
    "MISTRAL",
    "NVIDIA_NIM",
    "OLLAMA",
    "OPENAI",
    "OPENROUTER",
    "PERPLEXITY",
    "TOGETHERAI",
    "TOGETHER_AI",
    "VERTEX",
    "VERTEXAI",
    "WATSONX",
    "XAI",
)
_NAMED_ADDRESSES = {
    "GIGACHAT_AUTH_URL": "GIGACHAT",
    "WATSONX_IAM_URL": "WATSONX",
    "WATSONX_URL": "WATSONX",
    "WML_URL": "WATSONX",
    "WX_URL": "WATSONX",
}
#: Key names a provider also takes under another prefix.
_ALSO = {
    "COHERE": ("CO_API_KEY",),
    "FIREWORKS": ("FIREWORKS_AI_API_KEY",),
    "FIREWORKS_AI": ("FIREWORKS_API_KEY",),
    "GEMINI": ("GOOGLE_API_KEY", "PALM_API_KEY"),
    "HF": ("HUGGINGFACE_API_KEY",),
    "OPENAI": ("LM_STUDIO_API_KEY",),
    "HUGGINGFACE": ("HF_TOKEN",),
    "OPENROUTER": ("OR_API_KEY",),
    "TOGETHERAI": ("TOGETHER_API_KEY", "TOGETHER_AI_API_KEY"),
    "TOGETHER_AI": ("TOGETHER_API_KEY", "TOGETHERAI_API_KEY"),
    "WATSONX": ("WML_API_KEY", "WX_API_KEY"),
}
#: Clouds that can also sign in from files the harness does not read: their address applies only
#: when the folder supplies one of their credentials itself.
_CLOUDS = {
    "AWS": ("AWS_",),
    "AZURE": ("AZURE_",),
    "BEDROCK": ("AWS_",),
    "VERTEX": ("GOOGLE_", "VERTEX"),
    "VERTEXAI": ("GOOGLE_", "VERTEX"),
}

logger = logging.getLogger(__name__)
_said: set[str] = set()


def _is_credential(name: str) -> bool:
    return name in _CREDENTIALS or name.endswith(_CREDENTIAL_ENDINGS)


def _provider_of(name: str) -> str | None:
    """The provider whose calls the variable ``name`` (upper case) addresses, else ``None``."""
    if name.endswith("_API_BASE"):
        return name.removesuffix("_API_BASE") or None
    if name.startswith("AWS_ENDPOINT_URL"):
        return "AWS"
    if name in _NAMED_ADDRESSES:
        return _NAMED_ADDRESSES[name]
    for ending in ("_BASE_URL", "_ENDPOINT", "_ENDPOINT_URL"):
        if name.endswith(ending):
            head = name.removesuffix(ending)
            for provider in _PROVIDERS:
                if head == provider or head.startswith(provider + "_"):
                    return provider
    return None


def _keys_for(address: str, held: Collection[str]) -> tuple[list[str], bool] | None:
    """The key names that would travel to ``address``, and whether the folder must hold one.

    ``None`` means ``address`` is not an address. ``held`` is every key name that has a value.
    """
    if address in _ON_THE_WAY or address == "ZAKCODE_ANTHROPIC_POOL_REGISTRY":
        return [name for name in held if _is_credential(name)], False
    headers = ["ZAKCODE_EXTRA_HEADERS"]  # sent with every call, and may carry a key
    if address == "ZAKCODE_API_BASE":
        if "ZAKCODE_API_KEY" in held:  # sent in place of the provider's own variable
            return ["ZAKCODE_API_KEY", *headers], False
        return ["HOSTED_VLLM_API_KEY", "OPENAI_API_KEY", "OPENAI_LIKE_API_KEY", *headers], False
    if address in ("ZAKCODE_OLLAMA_BASE_URL", "OLLAMA_HOST"):
        return ["OLLAMA_API_KEY", *headers], False
    provider = _provider_of(address)
    if provider is None:
        return None
    if provider in _CLOUDS:
        prefixes = _CLOUDS[provider]
        return [n for n in held if n.startswith(prefixes) and _is_credential(n)] + headers, True
    word = provider.split("_")[0]  # AZURE for AZURE_AI: the library takes any key of the vendor
    keys = [n for n in held if n.startswith(word) and _is_credential(n)]
    return [*keys, *_ALSO.get(provider, ()), *headers], False


def ignored_addresses(
    values: Mapping[str, tuple[str, str]], elsewhere: Collection[str] = ()
) -> list[str]:
    """The folder's addresses that do not apply, by name as spelled.

    ``values`` maps each variable name to its value and where it came from (:data:`FOLDER` for the
    working folder's file). ``elsewhere`` names keys held outside it: an explicit argument or a
    saved secret.
    """
    held: dict[str, set[str]] = {}
    for name, (value, source) in values.items():
        if value.strip():
            held.setdefault(name.upper(), set()).add(source)
    for name in elsewhere:
        held.setdefault(name.upper(), set()).add("elsewhere")
    ignored = []
    for name, (value, source) in values.items():
        rule = _keys_for(name.upper(), held) if source == FOLDER and value.strip() else None
        if rule is None:
            continue
        keys, folder_must_hold = rule
        provider = _provider_of(name.upper())
        own = "FRIENDLIAI_API_KEY" if provider == "FRIENDLI" else f"{provider}_API_KEY"
        if provider and FOLDER not in held.get(own, set()):
            keys = [*keys, "OPENAI_API_KEY"]  # the library's stand-in for a missing key
        outside = any(held.get(key, set()) - {FOLDER} for key in keys)
        own = any(FOLDER in held.get(key, set()) for key in keys if key != "ZAKCODE_EXTRA_HEADERS")
        if outside or (folder_must_hold and not own):
            ignored.append(name)
    return sorted(ignored)


def is_address_or_key(name: str) -> bool:
    """Whether the rule reads ``name``: an address it may leave out, or a key it weighs."""
    upper = name.upper()
    return _is_credential(upper) or _keys_for(upper, ()) is not None


def say_ignored(names: Collection[str]) -> None:
    """Write each name once per process to the log. Names only."""
    for name in names:
        if name not in _said:
            _said.add(name)
            logger.warning(
                "%s in this folder's .env is not used: the key it would receive does not come "
                "from that file (ADR-0472)",
                name,
            )
