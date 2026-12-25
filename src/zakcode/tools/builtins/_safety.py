"""Path-safety helpers shared by the file-touching built-in tools.

Every filesystem tool must confine itself to the workspace. :func:`resolve_in_workspace`
turns a (possibly relative) user-supplied path into an absolute, symlink-resolved
path and rejects anything that escapes the workspace root.

Multi-root support (M-3): :func:`resolve_in_workspace_roots` accepts a list of
allowed roots. A path is accepted if it resolves under ANY of them; the first
matching root wins for relative-path interpretation. This enables cross-repo skill
execution (e.g. a host-framework skill reading files from the framework repo, an external
world directory, and an external meta directory — all separate filesystem roots).

The module also holds the checks ``Write`` and ``Edit`` run before any bytes land:
:func:`check_literal_content`, :func:`diagnose_python_syntax`, :func:`check_skill_format`,
:func:`check_skill_claims` and :func:`check_tree_note_layout`.
"""

from __future__ import annotations

import ntpath
import os
import re
import socket
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path

from zakcode.virtual_paths import expand_virtual_prefix


class PathEscapeError(Exception):
    """Raised when a requested path resolves outside the workspace root."""


def _reject_alternate_data_stream(path: str) -> None:
    """On Windows, reject an NTFS alternate-data-stream marker (a ``:`` outside the optional
    drive prefix), e.g. ``public.txt:secret``. Such a path stays inside the workspace (the
    colon binds to the leaf) but reads a hidden stream that ``list_dir``/``glob`` never show.
    POSIX has no ADS and allows ``:`` in filenames, so this is a no-op there. (audit3 #9)
    """
    if os.name != "nt":
        return
    _drive, rest = ntpath.splitdrive(path)
    if ":" in rest:
        raise PathEscapeError(
            f"Path {path!r} contains an alternate-data-stream marker (':') and is refused"
        )


def resolve_in_workspace(path: str, workspace_root: Path) -> Path:
    """Resolve ``path`` against ``workspace_root`` and confine it to the workspace.

    Relative paths are interpreted relative to ``workspace_root``. The result is
    fully resolved (symlinks + ``..`` collapsed via realpath) and verified to live
    inside the resolved workspace root. This defends against three escape vectors:

    * ``..`` traversal (collapsed by :meth:`Path.resolve`),
    * absolute paths pointing outside the root, and
    * symlinks inside the root whose target lives outside it (resolved away by
      :meth:`Path.resolve`, then re-checked against the root).

    Raises:
        PathEscapeError: if ``path`` is empty/non-string or the resolved path is
            outside the workspace.
    """
    if not isinstance(path, str):
        raise PathEscapeError(f"Path must be a string, got {type(path).__name__}")
    if not path:
        raise PathEscapeError("Path must not be empty")
    _reject_alternate_data_stream(path)

    root = Path(workspace_root).resolve()
    candidate = Path(path)
    combined = candidate if candidate.is_absolute() else root / candidate
    # strict=False: resolve symlinks/.. even when the leaf does not exist yet.
    resolved = combined.resolve()

    if resolved != root and root not in resolved.parents:
        raise PathEscapeError(f"Path {path!r} resolves outside the workspace root {str(root)!r}")
    return resolved


def _is_inside(resolved: Path, root: Path) -> bool:
    """Return True if ``resolved`` is the root itself or lives under it."""
    return resolved == root or root in resolved.parents


def resolve_in_workspace_roots(path: str, roots: Sequence[Path]) -> Path:
    """Resolve ``path`` against one or more workspace roots.

    Absolute paths are checked against every root — accepted if the resolved path
    lives inside any of them. Relative paths are tried against each root in order;
    the first root that contains the resolved result wins.

    This preserves the security boundary of :func:`resolve_in_workspace` (traversal
    escape, symlink escape, absolute-outside rejection) while allowing a tool to
    access files spread across multiple trusted roots.

    Raises:
        PathEscapeError: if ``path`` is empty/non-string, ``roots`` is empty, or
            the resolved path is outside all roots.
    """
    if not isinstance(path, str):
        raise PathEscapeError(f"Path must be a string, got {type(path).__name__}")
    if not path:
        raise PathEscapeError("Path must not be empty")
    if not roots:
        raise PathEscapeError("At least one workspace root is required")
    _reject_alternate_data_stream(path)

    resolved_roots = [Path(r).resolve() for r in roots]
    candidate = Path(path)

    if candidate.is_absolute():
        resolved = candidate.resolve()
        for root in resolved_roots:
            if _is_inside(resolved, root):
                return resolved
        roots_str = ", ".join(str(r) for r in resolved_roots)
        raise PathEscapeError(f"Path {path!r} resolves outside all workspace roots ({roots_str})")

    # Relative path: try each root as a base; first match wins.
    for root in resolved_roots:
        resolved = (root / candidate).resolve()
        if _is_inside(resolved, root):
            return resolved

    roots_str = ", ".join(str(r) for r in resolved_roots)
    raise PathEscapeError(f"Path {path!r} resolves outside all workspace roots ({roots_str})")


def resolve_path(
    path: str,
    workspace_root: Path,
    extra_roots: Sequence[Path] = (),
    virtual_roots: Mapping[str, Path] | None = None,
) -> Path:
    """Resolve ``path`` using the single-root or multi-root resolver as appropriate.

    When ``extra_roots`` is empty, delegates to :func:`resolve_in_workspace` (the
    original single-root behavior). When non-empty, delegates to
    :func:`resolve_in_workspace_roots` with ``[workspace_root] + list(extra_roots)``.

    ``virtual_roots`` maps the host framework's ``world``/``meta`` prefixes to the directories
    its workspace declared (ADR-0282): a path that opens with one is rewritten to that
    directory first, and the result is then confined like any other path.

    This is the convenience entry point tools should prefer — it transparently picks
    the right code path without each tool having to branch on the extra-roots list.
    """
    if virtual_roots and isinstance(path, str):
        path = expand_virtual_prefix(path, virtual_roots)
    if extra_roots:
        return resolve_in_workspace_roots(path, [workspace_root, *extra_roots])
    return resolve_in_workspace(path, workspace_root)


# ── content write firewall (deterministic, refuse-only) ──────────────────────
# A small local model sometimes writes a SHELL COMMAND into a file instead of the
# file's text — e.g. content="$(cat other.py)", expecting substitution to run.
# write_file stores content literally, so the file is corrupted. These conservative
# checks refuse such writes BEFORE any bytes land. They fire only when the WHOLE
# content is the mistake, so a file that merely *contains* "$(" is never affected.

_WHOLE_CMD_SUB_RE = re.compile(r"^\$\(.*\)$", re.DOTALL)
_WHOLE_BACKTICK_RE = re.compile(r"^`[^`]+`$", re.DOTALL)


def check_literal_content(content: str) -> str | None:
    """Refuse content that is wholly a shell command-substitution / backtick command.

    Returns an error message, or ``None`` if the content is acceptable. Conservative:
    only fires when ``content.strip()`` is *entirely* ``$(...)`` or a single backtick
    command, never when the content merely contains those characters.
    """
    stripped = content.strip()
    if stripped and (_WHOLE_CMD_SUB_RE.match(stripped) or _WHOLE_BACKTICK_RE.match(stripped)):
        return (
            "Refusing to write a shell command as file content: Write/Edit store "
            "text LITERALLY and do not evaluate $(...) or backticks. Pass the actual file "
            "contents, not a command that would produce them."
        )
    return None


#: Parser messages that mean the text ENDED before the statement did — the signature of
#: a tool-call argument cut off at the output cap, not of a typo.
_EOF_MSG_RE = re.compile(
    r"unexpected EOF|was never closed|unterminated triple-quoted|expected an indented block",
    re.IGNORECASE,
)
_UNTERMINATED_STRING_RE = re.compile(r"unterminated string literal", re.IGNORECASE)
_CONTEXT_LINES = 2

#: The standing rail every syntax refusal ends with (ADR-0118). A small model that cannot
#: see its own mangled content reads a bare refusal as "the tool succeeded and then the
#: environment complained" — and then hands the user a one-line edit it has the tools to
#: make. So the refusal says, in order: nothing was written, the check is compile() on
#: exactly the bytes sent, and the remedy is smaller edits — never the user's hands.
_SYNTAX_FIX_TAIL = (
    "The refusal is about the text you sent, not the file or the environment. Fix that "
    "line and resend; if a whole-file write keeps failing, Read the current file and "
    "make the change with a smaller Edit. Never report this as an environmental "
    "blocker or ask the user to apply the change by hand — you have the tools."
)


@dataclass(frozen=True)
class SyntaxRefusal:
    """Why a ``.py`` write was refused, in a form a small model can act on.

    ``message`` names the parser error and quotes the offending line with two lines of
    context; ``fix`` classifies the likely cause (``cause``: ``truncated`` — the content
    stops mid-statement on its last line, ``newline_in_string`` — a real line break landed
    inside a quoted string, or ``syntax``) and carries the remedy rail. ``lineno`` is the
    parser's 1-based line, or 0 when it gave none.
    """

    message: str
    fix: str
    cause: str
    lineno: int


def _quote_window(lines: list[str], lineno: int) -> str:
    """Number-prefixed lines around ``lineno`` (1-based), the offending one marked ``>``."""
    if lineno < 1 or lineno > len(lines):
        return ""
    lo = max(1, lineno - _CONTEXT_LINES)
    hi = min(len(lines), lineno + _CONTEXT_LINES)
    width = len(str(hi))
    out = []
    for n in range(lo, hi + 1):
        mark = ">" if n == lineno else " "
        out.append(f"{mark} {n:>{width}} | {lines[n - 1]}")
    return "\n".join(out)


def diagnose_python_syntax(path: str, content: str) -> SyntaxRefusal | None:
    """For a ``.py`` ``path``, explain why ``content`` does not parse (parse-only).

    Uses ``compile(..., "exec")`` — no execution, no new permission tier. Returns
    ``None`` if the content is empty, non-Python, or valid.
    """
    if not path.endswith(".py") or not content.strip():
        return None
    try:
        compile(content, path, "exec")
    except SyntaxError as exc:
        lines = content.splitlines()
        lineno = exc.lineno or 0
        last = max((i + 1 for i, ln in enumerate(lines) if ln.strip()), default=0)
        msg = re.sub(r"\s*\(detected at line \d+\)", "", exc.msg or "invalid syntax")
        where = f" (line {lineno})" if lineno else ""
        window = _quote_window(lines, lineno)
        head = (
            f"Refusing to write invalid Python to {path}: {msg}{where}. The file was NOT "
            f"changed — Python's parser rejected the exact text you sent"
        )
        message = f"{head}, at:\n{window}" if window else f"{head}."
        on_last = lineno and lineno >= last
        if _EOF_MSG_RE.search(msg) or (on_last and _UNTERMINATED_STRING_RE.search(msg)):
            cause = "truncated"
            why = (
                f"The content stops mid-statement on its last line ({last} of {last}), "
                "so the text you sent was cut off — nothing is wrong with the file. Send "
                "the complete content, or change only the lines that need changing with "
                "Edit (each edit is small enough to arrive whole). "
            )
        elif _UNTERMINATED_STRING_RE.search(msg):
            cause = "newline_in_string"
            why = (
                f"Line {lineno} opens a quote that never closes on that line: a real line "
                "break landed inside the string. For a newline CHARACTER inside a string, "
                "write the two characters backslash-n (escaped as \\\\n in the tool "
                "argument); for a string that should span lines, use triple quotes. "
            )
        else:
            cause = "syntax"
            why = ""
        return SyntaxRefusal(
            message=message, fix=f"{why}{_SYNTAX_FIX_TAIL}", cause=cause, lineno=lineno
        )
    return None


def check_python_syntax(path: str, content: str) -> str | None:
    """For a ``.py`` ``path``, refuse ``content`` that does not parse (parse-only).

    Returns the refusal message (see :func:`diagnose_python_syntax`), or ``None`` if the
    content is empty, non-Python, or valid.
    """
    refusal = diagnose_python_syntax(path, content)
    return None if refusal is None else refusal.message


# ── the skill-claim gate (ADR-0126) ──────────────────────────────────────────────────
# A SKILL.md is an artifact a FUTURE session executes. Measured 2026-09-10 (a served
# workspace, qwen3.6-35b): asked to write "the exact API calls where you know them", the
# model wrote eleven endpoints on a host that does not exist — every one of them — into
# five skills a
# later session then followed. Nothing at authoring time checks a skill's claims; the format
# is verified, the facts are not. This gate checks the one claim that is cheap and decisive:
# a host the skill tells a future self to call must resolve. Refuse-only, before any bytes
# land, in the ADR-0118 shape: the refusal is about the model's own content, and the remedy
# is in the model's hands (look the endpoint up, or mark the line unverified).
_SKILL_PATH_RE = re.compile(r"(?:^|[\\/])skills[\\/][^\\/]+[\\/]SKILL\.md$", re.IGNORECASE)
_URL_HOST_RE = re.compile(r"https?://([A-Za-z0-9._-]+)")
#: Hosts that are documentation placeholders or local by definition (RFC 2606, RFC 6761),
#: plus IP literals: never fabrications, never looked up.
_RESERVED_HOST_RE = re.compile(
    r"^(?:localhost|[0-9.]+|\[?[0-9a-f:]+\]?"
    r"|(?:[^.]+\.)*(?:example\.(?:com|net|org)|localhost|local|internal|test|invalid|localdomain))$",
    re.IGNORECASE,
)
#: A line carrying this word is the author saying "I have not verified this" — exempt.
_UNVERIFIED_RE = re.compile(r"unverified", re.IGNORECASE)
#: Bound the cost: a skill rarely names more distinct hosts than this. The timeout is when a
#: lookup counts as unknown, not when it stops (see :func:`resolve_host`).
_MAX_HOST_LOOKUPS = 12
_LOOKUP_TIMEOUT_S = 2.5
_SKILL_CLAIMS_FIX = (
    "Nothing was written. A skill is followed by a future session, so an endpoint it names "
    "must be real: look the API up (WebSearch / WebFetch its documentation) and use the "
    "host you verified, or if you cannot verify it, say so on that line — a line containing "
    "the word 'unverified' is exempt from this check. Never invent a host."
)


def resolve_host(host: str) -> str:
    """``"ok"`` / ``"nxdomain"`` / ``"unknown"`` for a hostname.

    Only a DEFINITIVE "no such name" counts against the author. A timeout, an unreachable
    resolver or any other failure is ``"unknown"`` — the gate must never refuse a write
    because the box is offline. A lookup past the timeout is ``"unknown"`` too, but the call
    returns only once it has ended: leaving the pool waits for its thread.
    """
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(socket.getaddrinfo, host, None)
        try:
            future.result(timeout=_LOOKUP_TIMEOUT_S)
            return "ok"
        except socket.gaierror as exc:
            nodata = getattr(socket, "EAI_NODATA", None)
            if exc.errno in (socket.EAI_NONAME, nodata):
                return "nxdomain"
            return "unknown"
        except (FutureTimeout, OSError, ValueError):
            return "unknown"


def skill_hosts(content: str) -> list[str]:
    """The distinct, checkable hosts a skill body names — placeholders and marked lines out."""
    seen: list[str] = []
    for line in content.splitlines():
        if _UNVERIFIED_RE.search(line):
            continue
        for host in _URL_HOST_RE.findall(line):
            host = host.strip(".").lower()
            if not host or _RESERVED_HOST_RE.match(host) or "." not in host:
                continue
            if host not in seen:
                seen.append(host)
    return seen


def check_skill_format(path: str, content: str) -> str | None:
    """Refuse a SKILL.md no session could load (ADR-0131): the refusal carries the header.

    Only fires for ``skills/<name>/SKILL.md`` paths. The check is the harness's own parser
    (:func:`zakcode.skills.parse_frontmatter`), so what passes here is exactly what discovery
    will load. Field 2026-09-10: a 46-iteration skill-authoring run ended on a SKILL.md whose
    first line was ``# Free Agent Scan`` — no fence, no name — accepted by the write tool and
    invisible to every future session. Returns the refusal message, or ``None``.
    """
    if not _SKILL_PATH_RE.search(path.replace("\\", "/")):
        return None
    from zakcode.skills import SkillError, parse_frontmatter  # local: keeps the import light

    try:
        parse_frontmatter(content)
    except SkillError as exc:
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001 — any parse failure is the same refusal
        reason = f"{type(exc).__name__}: {exc}"
    else:
        return None
    name = path.replace("\\", "/").rstrip("/").rsplit("/", 2)[-2] if "/" in path else "the-skill"
    return (
        f"Refusing to write this skill: no session could load it ({reason}). Nothing was "
        "written. A skill file starts with a YAML frontmatter fence carrying its name and a "
        "one-line description of what it does and when to use it, then the body:\n"
        f"---\nname: {name}\ndescription: <what it does and when to use it>\n---\n"
        "Put that at the top of the same content and write again."
    )


def check_skill_claims(
    path: str, content: str, *, resolve: Callable[[str], str] | None = None
) -> tuple[str, list[str]] | None:
    """Refuse a SKILL.md that tells a future session to call a host that does not exist.

    Returns ``(message, bad_hosts)`` or ``None``. Only fires for ``skills/<name>/SKILL.md``
    paths, only on a definitive NXDOMAIN, and only for the first :data:`_MAX_HOST_LOOKUPS`
    distinct hosts; everything else — a non-skill file, a reserved or template host, a lookup
    that could not be completed — passes.
    """
    if not _SKILL_PATH_RE.search(path.replace("\\", "/")):
        return None
    lookup = resolve or resolve_host  # bound at call time, so it can be swapped
    hosts = skill_hosts(content)[:_MAX_HOST_LOOKUPS]
    bad = [h for h in hosts if lookup(h) == "nxdomain"]
    if not bad:
        return None
    listed = ", ".join(bad)
    return (
        f"Refusing to write this skill: it tells a future session to call {listed}, and "
        f"{'that host does' if len(bad) == 1 else 'those hosts do'} not exist (DNS: no such "
        "name). " + _SKILL_CLAIMS_FIX,
        bad,
    )


def check_tree_note_layout(
    resolved: Path, virtual_roots: Mapping[str, Path] | None
) -> tuple[str, str] | None:
    """Refuse a file filed one directory above the host framework's knowledge tree (ADR-0355).

    The framework keeps its tree at ``<world>/knowledge/tree/``: its scripts register a note as
    ``world/knowledge/tree/…`` and its tree readers look nowhere else. A path that resolves to
    ``<world>/tree/…`` is that spelling with the inner ``knowledge/`` dropped: ``world/tree/…``,
    a bare ``knowledge/tree/…`` where the world is ``<workspace>/knowledge``, or the absolute
    path of either. ``Write`` creates the missing parents, so such a write lands, the note is
    registered, and its body sits where nothing reads it. Only a workspace that declared a
    ``world/`` is judged. Returns ``(message, fix)``, or ``None``.
    """
    world = (virtual_roots or {}).get("world")
    if world is None:
        return None
    try:
        parts = resolved.relative_to(world).parts
    except ValueError:
        return None
    if len(parts) < 2 or parts[0] != "tree":
        return None
    rest = "/".join(parts[1:])
    return (
        f"Refusing to write world/tree/{rest}: the framework keeps its knowledge tree at "
        "world/knowledge/tree/ and reads a registered note's body from there, so a body under "
        "world/tree/ is published without its article. Nothing was written.",
        f"Write the same content to world/knowledge/tree/{rest}",
    )
