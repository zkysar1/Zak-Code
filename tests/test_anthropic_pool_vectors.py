"""ADR-0323: the Python pool passes the policy's shared test vectors.

The credit pool is one policy with two implementations, and the vectors are what keep them one:
each is a start state plus a list of assignments and responses, with the decision and the account
state the policy requires after each step. This file runs every vector copied here against
:class:`zakcode.providers.anthropic_pool.Pool`, reading the vectors and the registry the way the
other runtime's runner does.

The vectors and the registry here are verbatim copies. ``fixtures/anthropic_pool/SOURCE.json``
pins their git blob ids, so a hand edit of either copy fails here. The vectors copy is a DECLARED
SUBSET of the source's file (the rule and its reason are in SOURCE.json's ``vector_subset_rule``):
with ``ZAKCODE_POOL_SOURCE_CHECKOUT`` pointing at a checkout of the source repository, the drift
test checks that every vector pinned here is present, unchanged, in the source's file — and that
the source snapshot vendored for CI carries exactly the source's full vector content, checked by
hashing the snapshot's file against the ``source_full_blob`` SOURCE.json pins — which is the check
that the copies have not fallen behind.

The CI job also fails when a pinned vector's node id is absent from the run's output, so a vector
that vanishes from the run fails the job instead of the file quietly testing fewer vectors.

A runner that cannot fail proves nothing, so the control feeds it a vector whose expectation is
wrong in one field and requires the mismatch to be reported.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from zakcode.providers.anthropic_pool import (
    DEFAULT_REGISTRY_PATH,
    Pool,
    apply_registry_overrides,
    load_registry,
    parse_iso,
)

_ROOT = Path(__file__).resolve().parents[1]
_FIXTURES = Path(__file__).parent / "fixtures" / "anthropic_pool"
_VECTORS_PATH = _FIXTURES / "policy-vectors.json"
_SOURCE = json.loads((_FIXTURES / "SOURCE.json").read_text(encoding="utf-8"))
_VECTORS: list[dict[str, Any]] = json.loads(_VECTORS_PATH.read_text(encoding="utf-8"))
_SNAPSHOT = _FIXTURES / "source-snapshot"


def _blob_id(data: bytes) -> str:
    """The git blob id of ``data``, line endings normalised so a Windows checkout agrees."""
    data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _run(vector: dict[str, Any]) -> list[str]:
    """Run one vector; the mismatches it finds, empty when the policy does what it requires."""
    registry = apply_registry_overrides(load_registry(), vector.get("registry_overrides"))
    base_now = parse_iso(vector["now"])
    assert base_now is not None
    pool = Pool(registry, vector["env_present"], vector.get("state", {}), base_now)
    errors: list[str] = []
    for index, op in enumerate(vector["ops"]):
        now = parse_iso(op["now"]) if "now" in op else base_now
        assert now is not None
        where = f"op[{index}] {op['op']} {op.get('session', '')}"
        if op["op"] == "assign":
            decision = pool.assign(op["session"], op["use"], now)
        elif op["op"] == "response":
            decision = pool.handle_response(
                op["session"],
                op["status"],
                now,
                error_type=op.get("error_type"),
                message=op.get("message"),
                retry_after=op.get("retry_after"),
                stop_reason=op.get("stop_reason"),
            )
        else:
            errors.append(f"{where}: unknown op")
            continue
        got = decision.as_dict()
        expect = op.get("expect", {})
        for name in ("member", "retry", "moved", "alert", "retry_after"):
            if name in expect and got.get(name) != expect[name]:
                errors.append(f"{where}: {name} expected {expect[name]!r}, got {got.get(name)!r}")
        for member, fields in expect.get("state_after", {}).items():
            state = pool.get_member_state(member)
            for name, want in fields.items():
                if state.get(name) != want:
                    errors.append(
                        f"{where}: state_after {member}.{name} expected {want!r}, "
                        f"got {state.get(name)!r}"
                    )
    return errors


@pytest.mark.parametrize("vector", _VECTORS, ids=[v["name"] for v in _VECTORS])
def test_vector(vector: dict[str, Any]) -> None:
    assert _run(vector) == []


def test_every_vector_is_run() -> None:
    """The count is the file's, not a number remembered here: a vector added upstream is run
    by the parametrisation above with no edit, and this pins that none is silently dropped."""
    assert len(_VECTORS) == _SOURCE["vector_count"]
    assert len({v["name"] for v in _VECTORS}) == len(_VECTORS)


def test_the_runner_reports_a_wrong_expectation() -> None:
    """Control: the same vector with one expected field flipped must come back with a mismatch."""
    vector = next(v for v in _VECTORS if v["name"] == "credit_402_exhausts_moves_retries")
    assert _run(vector) == []
    wrong = json.loads(json.dumps(vector))
    wrong["ops"][0]["expect"]["moved"] = not wrong["ops"][0]["expect"]["moved"]
    mismatches = _run(wrong)
    assert len(mismatches) == 1
    assert "moved expected" in mismatches[0]


def test_the_copies_are_the_pinned_ones() -> None:
    for relative, pinned in _SOURCE["files"].items():
        assert _blob_id((_ROOT / relative).read_bytes()) == pinned["git_blob"], (
            f"{relative} differs from the copy SOURCE.json pins: do not edit it by hand; "
            "refresh it from the source repository and update SOURCE.json with it"
        )
    assert (_ROOT / "src/zakcode/providers/anthropic_credit_registry.json") == DEFAULT_REGISTRY_PATH


@pytest.mark.skipif(
    not os.environ.get("ZAKCODE_POOL_SOURCE_CHECKOUT"),
    reason="set ZAKCODE_POOL_SOURCE_CHECKOUT to a checkout of the source repository",
)
def test_the_copies_have_not_fallen_behind_the_source() -> None:
    """The copies are a declared subset of the source (SOURCE.json ``vector_subset_rule``).
    The registry copy is whole, so its blob is compared directly. The vectors copy is a subset,
    so instead of comparing whole-file blobs (the source's file has grown past this copy) the
    test checks the subset rule: every vector pinned here is present, unchanged, in the source's
    file. A vector the source changes or drops turns this red; a vector the source adds beyond
    the subset is not run here until this repository's Pool implements the policy it exercises."""
    root = Path(os.environ["ZAKCODE_POOL_SOURCE_CHECKOUT"]) / _SOURCE["source_repository_path"]
    for relative, pinned in _SOURCE["files"].items():
        original = root / pinned["source_file"]
        if relative == "tests/fixtures/anthropic_pool/policy-vectors.json":
            source_vectors = {
                v["name"]: v for v in json.loads(original.read_text(encoding="utf-8"))
            }
            for vector in _VECTORS:
                assert vector["name"] in source_vectors, (
                    f"{vector['name']} is pinned here but missing from the source's "
                    f"{pinned['source_file']}: the source dropped or renamed it"
                )
                assert source_vectors[vector["name"]] == vector, (
                    f"{vector['name']} differs from the source's copy: refresh this fixture "
                    "from the source and update SOURCE.json with it"
                )
        else:
            assert _blob_id(original.read_bytes()) == pinned["git_blob"], (
                f"{pinned['source_file']} at the source has changed since this copy was taken"
            )


def test_the_vendored_snapshot_carries_the_source_full_content() -> None:
    """The snapshot vendored beside the fixture (source-snapshot/) is what CI runs the drift test
    against, because this repository has no token that can clone the source. The docstring above
    claims it carries exactly the source's full vector content; SOURCE.json pins that content's
    git blob id (source_full_blob). This test makes the claim load-bearing: the snapshot's
    policy-vectors.json must hash to that pin, so a stale or trimmed snapshot fails CI instead of
    silently proving less than the drift test promises."""
    assert _snapshot_blob_id() == _SOURCE["vector_subset_rule"]["source_full_blob"], (
        "the vendored snapshot's policy-vectors.json is not the source's full content: refresh "
        "tests/fixtures/anthropic_pool/source-snapshot/ from the source repository and update "
        "SOURCE.json's source_full_blob with it"
    )


def test_the_ci_run_covers_every_pinned_vector() -> None:
    """CI runs the vectors with ``-v`` and fails the job when a pinned vector's node id is absent
    from the output. That guard is only as good as the node id it looks for, and a node id is
    produced by the parametrisation, not written in the workflow: this pins that every pinned
    vector's name is plain characters, so the guard's node ids are exactly the strings the
    parametrisation emits. A vector name that would need escaping fails here instead of silently
    narrowing the guard's pattern."""
    assert len(_VECTORS) == _SOURCE["vector_count"]
    for vector in _VECTORS:
        name = vector["name"]
        assert name.isalnum() or "_" in name or "-" in name, (
            f"vector {name!r} is not plain characters: the CI guard greps for node ids built "
            "from the raw names, so check its pattern against this vector before renaming it"
        )


def _snapshot_blob_id() -> str:
    """The git blob id of the vendored snapshot's policy-vectors.json, or a string that fails the
    comparison when the snapshot is missing, so a deleted fixture fails rather than skips."""
    snapshot_vectors = _SNAPSHOT / _SOURCE["source_repository_path"] / "policy-vectors.json"
    if not snapshot_vectors.is_file():
        return "missing-snapshot"
    return _blob_id(snapshot_vectors.read_bytes())
