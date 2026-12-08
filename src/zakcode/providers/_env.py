"""Pre-litellm environment defaults (imported FIRST by the providers package).

litellm reads ``LITELLM_LOG`` while it is being imported, and configures its own
"LiteLLM" logger then — so a default set any later (a logger ``setLevel``, a
``load_settings()``-time export) cannot quiet its import-time WARNING chatter
(missing optional backends like botocore). Every route to litellm runs the
``zakcode.providers`` package ``__init__`` first, and that ``__init__`` imports
this module before anything that imports litellm — making this the one place the
default is guaranteed to land in time. ``setdefault`` so an operator's explicit
``LITELLM_LOG`` always wins. (D20 rider; the CLI keeps a harmless backstop.)

litellm also loads a ``.env`` of its own while it is imported, found by walking up from
its install folder (from the working directory in some launches, ``python -c`` and
``python -m zakcode`` among them), unless ``LITELLM_MODE`` says otherwise (ADR-0437;
https://raw.githubusercontent.com/BerriAI/litellm/v1.86.2/litellm/__init__.py and
https://raw.githubusercontent.com/theskumar/python-dotenv/v1.2.2/src/dotenv/main.py). The
provider therefore imports litellm inside :func:`litellm_import_mode`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

os.environ.setdefault("LITELLM_LOG", "ERROR")


@contextmanager
def litellm_import_mode() -> Iterator[None]:
    """Import litellm inside this: with no mode named, its own ``.env`` load stays off.

    ``LITELLM_MODE`` is set only while the import runs, so a program zakcode starts inherits the
    environment it would have had. A mode the environment already names is left alone (ADR-0437).
    """
    if "LITELLM_MODE" in os.environ:
        yield
        return
    os.environ["LITELLM_MODE"] = "PRODUCTION"
    try:
        yield
    finally:
        os.environ.pop("LITELLM_MODE", None)
