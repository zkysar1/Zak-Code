"""Which scripts and suites a task runner ran: ``make x``, ``npm run x`` (ADR-0467).

The outputs are what the runners print, taken from GNU make 4.3, npm 11, pnpm 9, yarn 1, bun 1.5,
just 1.60, deno 2.9 and poe 0.49. Only the whole turns at the end start a runner: ``poe``, which the
tests always have, and ``make`` where there is one.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.test_runs_and_texts import _Turn
from zakcode.agent import recipe
from zakcode.agent.recipe import RecipeCursor
from zakcode.agent.task_runners import Ran, what_it_ran
from zakcode.messages import ToolResultBlock
from zakcode.providers.base import ToolCall

_MAKEFILE = """
URL = https://example.org
PY ?= python3
OUT := out/data.txt
NAME = a
FILE = $(NAME).py
.PHONY: gen quiet both soft tests

gen:
	python3 a.py
silent old docs:
	@python3 a.py
older: old
	echo older
quiet:
	@$(PY) a.py
var: ; $(PY) a.py --all $(ARGS)
long:
	python3 \\
		a.py --x
both: gen
	echo both
soft: silent
	echo soft
lint:
	echo linted a.py
fix:
	-python3 a.py
help:
	@echo "python3 a.py"
$(OUT): a.py
	python3 a.py > $@
%.csv: a.py
	python3 a.py $@
data: $(OUT)
	echo data
any: $(wildcard *.x)
	echo any
nest:
	$(MAKE) gen || true
sub:
	$(MAKE) -C sub gen
loop:
	for t in gen lint; do $(MAKE) $$t; done
paid:
	echo $$HOME; python3 a.py
mixed:
	-$(MAKE) bad
	python3 a.py
bad:
	false
tests:
	@python3 a.py
twice:
	@python3 $(FILE)
alike:
	@$(PY) a.py $(ARGS) --all
	python3 b.py --all
near:
	@python3 a.py
	python3 a.pyw
only:
	$(PY) $(FILE)
hushed:
	@$(PY) $(FILE)
named:
	@X=./a.py; $$X
say:
	echo silent
each:
	for f in a.py b.py; do python3 $$f; done
"""
_MIXED = """make bad
make[1]: *** [Makefile:55: bad] Error 1
make: [Makefile:52: mixed] Error 2 (ignored)
"""
_RAN = "python3 a.py\nfine\n"
_BAD = "python3 a.py\nmake: *** [Makefile:8: gen] Error 3\n"
_NESTED = "make gen || true\nmake[1]: Entering directory '/w'\npython3 a.py\n"


def _verdict(root: Path, files: dict[str, str], command: str, output: str, **data: object) -> str:
    """What the gate makes of ``a.py`` when that was written and then ``command`` run."""
    cursor = _after(root, files, command, output, **data)
    if cursor.verified:
        return "ran"
    return "may have" if cursor.already_ran("a.py") else "did not"


def _after(
    root: Path,
    files: dict[str, str],
    command: str,
    output: str,
    leaves: str = "x = 1\n",
    **data: object,
) -> RecipeCursor:
    """The gate behind ``command``, which ``leaves`` that text in ``a.py``."""
    for path, text in {**files, "a.py": "x = 1\n"}.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    cursor = RecipeCursor(enabled=True, workspace_root=root)
    path = {"path": str(root / "a.py")}
    wrote = ToolCall(id="w", name="write_file", arguments={**path, "content": "x = 1\n"})
    cursor.observe([wrote], [ToolResultBlock(tool_use_id="w", output="Wrote it", data=path)])
    (root / "a.py").write_text(leaves, encoding="utf-8")
    ran = ToolCall(id="b", name="bash", arguments={"command": command})
    code = data.setdefault("exit_code", 0)
    result = ToolResultBlock(tool_use_id="b", output=output, is_error=bool(code), data=data)
    cursor.observe([ran], [result])
    return cursor


@pytest.mark.parametrize(
    ("command", "output", "verdict"),
    [
        ("make gen", _RAN, "ran"),
        ("make", _RAN, "ran"),
        ("gmake gen", _RAN, "ran"),
        ("cd . && make gen && echo ok", _RAN, "ran"),
        ("make lint gen", "echo linted a.py\nlinted a.py\n" + _RAN, "ran"),
        ("make -j 4 gen", _RAN, "ran"),
        ("make lint", "echo linted a.py\nlinted a.py\n", "did not"),
        ("make lint PY=python", "echo linted a.py\nlinted a.py\n", "did not"),
        ("make -j 4 lint", "echo linted a.py\nlinted a.py\n", "did not"),
        ("make mixed", _MIXED + "python3 a.py\nfine\n", "ran"),
        ("make mixed; echo $?", _MIXED + "python3 a.py\nfine\n0\n", "ran"),
        ("make say", "echo silent\nsilent\n", "did not"),
        ("make both", _RAN + "echo both\nboth\n", "ran"),
        ("make var", "python3 a.py --all \nfine\n", "ran"),
        ("make var PY=python3.12 ARGS=-x", "python3.12 a.py --all -x\nfine\n", "ran"),
        ("make long", "python3 \\\n\ta.py --x\nfine\n", "ran"),
        ("/usr/bin/make gen", _RAN, "ran"),
        ("make paid", "echo $HOME; python3 a.py\n/root\nfine\n", "ran"),
        ("make out/data.txt", "python3 a.py > out/data.txt\n", "ran"),
        ("make data", "python3 a.py > out/data.txt\necho data\ndata\n", "ran"),
        ("make data", "echo data\ndata\n", "did not"),
        ("make x.csv", "python3 a.py x.csv\nfine\n", "ran"),
        # Its line is there, but behind it the runner went on, or is in doubt itself.
        ("make fix", "python3 a.py\nmake: [Makefile:22: fix] Error 3 (ignored)\n", "may have"),
        ("make mixed gen || true", _MIXED + _BAD, "may have"),
        ("make -i gen", _RAN, "may have"),
        ("make -is gen", "fine\n", "may have"),
        ("make each", "for f in a.py b.py; do python3 $f; done\nfine\n", "may have"),
        ("make --ignore-errors gen", _RAN, "may have"),
        ("make gen; ls", _RAN + "a.py\n", "may have"),
        ("make any", _RAN + "echo any\nany\n", "may have"),
        ("make other", _RAN, "may have"),
        ("make loop", "for t in gen lint; do make $t; done\n" + _RAN, "may have"),
        ("make nest", _NESTED + "make[1]: *** [Makefile:8: gen] Error 3\n", "may have"),
        ("make nest", _NESTED + "fine\n", "ran"),
        ("make gen || true", _BAD, "may have"),
        ("make gen || true", _RAN, "ran"),
        ("make gen 2>&1 | tail -2", _BAD, "may have"),
        ("printf x; make gen", "x" + _RAN, "ran"),
        ("printf x; make data", "xpython3 a.py > out/data.txt\necho data\ndata\n", "may have"),
        ("printf 'python3 '; make gen", "python3 " + _RAN, "ran"),
        # It runs these without a word.
        ("make quiet", "fine\n", "ran"),
        ("make twice", "fine\n", "ran"),
        ("make alike", "fine\npython3 b.py --all\n", "ran"),
        ("make near", "fine\npython3 a.pyw\n", "ran"),
        ("make only", _RAN, "ran"),
        ("make hushed", "all is well\n", "ran"),
        ("make named", "fine\n", "may have"),
        ("make -s loop gen", "fine\nfine\n", "ran"),
        ("make tests > log.txt", "", "ran"),
        ("make silent", "fine\n", "ran"),
        ("make silent", "make: 'silent' is up to date.\n", "did not"),
        ("make silent > log.txt", "", "ran"),
        ("make quiet > log.txt", "", "ran"),
        ("make old", "make: 'old' is up to date.\n", "did not"),
        ("make old silent", "make: 'old' is up to date.\nfine\n", "may have"),
        ("make old silent", "make: 'old' is up to date.\n", "may have"),
        (
            "make old; make lint",
            "make: 'old' is up to date.\necho linted a.py\nlinted a.py\n",
            "may have",
        ),
        ("make -C . old", "make: Entering directory '/w'\nmake: 'old' is up to date.\n", "did not"),
        ("make old | tail -1", "make: 'old' is up to date.\n", "may have"),
        ("make gne", "make: *** No rule to make target 'gne'.  Stop.\n", "did not"),
        ("make gne > log.txt", "", "may have"),
        ("make old", "fine\n", "ran"),
        ("make old > log.txt", "", "may have"),
        ("make docs > log.txt", "", "may have"),
        ("make y.csv > log.txt", "", "may have"),
        ("make -s gen", "fine\n", "ran"),
        ("make --silent var", "fine\n", "ran"),
        ("make --quiet lint", "linted a.py\n", "did not"),
        ("make lint | tail -1", "linted a.py\n", "did not"),
        # Nobody knows how it ended, unless `make` would have said that it failed.
        ("make gen | tail -5", _RAN, "ran"),
        ("make gen | tail -5 | cat", _RAN, "ran"),
        ("make quiet | cat", "fine\n", "ran"),
        ("make gen | tail -1", "fine\n", "may have"),
        ("(make gen | tail -1) | cat", "fine\n", "may have"),
        ("make only | tail -1", "all is well\n", "may have"),
        ("make gen | tail -5", _BAD, "may have"),
        ("make gen > log.txt || true", "", "may have"),
        ("make gen &", "", "may have"),
        ("make soft", "echo soft\nsoft\n", "ran"),
        ("make older", "echo older\nolder\n", "may have"),
        # These run nothing, or only say so.
        ("make -n gen", "python3 a.py\n", "did not"),
        ("make --dry-run gen", "python3 a.py\n", "did not"),
        ("make -kn gen", "python3 a.py\n", "did not"),
        ("make -n gen; make lint", "python3 a.py\necho linted a.py\nlinted a.py\n", "did not"),
        ("make help", "python3 a.py\n", "did not"),
        ("cat Makefile; make lint", _MAKEFILE + "echo linted a.py\nlinted a.py\n", "did not"),
        # The tasks of another folder, or in another file.
        ("make sub", "make -C sub gen\npython3 ../a.py\nfine\n", "ran"),
        ("make -C sub gen", "python3 ../a.py\nfine\n", "ran"),
        ("make -Otarget gen", _RAN, "ran"),
        ("make -Csub gen", "python3 ../a.py\nfine\n", "ran"),
        ("make -Csub inner", "python3 ../a.py\nfine\n", "ran"),
        ("make --directory=sub gen", "python3 ../a.py\nfine\n", "ran"),
        ("cd sub && make gen", "python3 ../a.py\nfine\n", "ran"),
        ("make -f sub/Makefile gen", "python3 ../a.py\nfine\n", "may have"),  # not in `sub`
        ("make -f other.mk gen", "python3 a.py --other\nfine\n", "ran"),
        ("make -fother.mk gen", "python3 a.py --other\nfine\n", "ran"),
        ("cd sub/deep && make gen", "make: *** No rule to make target 'gen'.  Stop.\n", "did not"),
        ("cd none && make gen", _RAN, "did not"),
    ],
)
def test_make_prints_what_it_runs(tmp_path: Path, command: str, output: str, verdict: str) -> None:
    files = {
        "Makefile": _MAKEFILE,
        "sub/Makefile": "gen inner:\n\tpython3 ../a.py\n",
        "sub/deep/x": "",
        "old": "",
        "docs/x": "",
        "tests/x": "",
        "out/data.txt": "",
        "y.csv": "",
        "other.mk": "gen:\n\tpython3 a.py --other\n",
    }
    assert _verdict(tmp_path, files, command, output) == verdict


@pytest.mark.parametrize(
    ("line", "verdict"),
    [
        ("", "ran"),
        (".IGNORE:", "may have"),
        (".ONESHELL:", "may have"),
        ("ifdef X", "ran"),
    ],
)
def test_a_makefile_can_make_a_printed_line_less_sure(
    tmp_path: Path, line: str, verdict: str
) -> None:
    files = {"Makefile": f"{line}\ngen:\n\tpython3 a.py\n"}
    assert _verdict(tmp_path, files, "make gen", _RAN) == verdict


@pytest.mark.parametrize(
    ("line", "output", "verdict"),
    [
        ("", "fine\n", "ran"),
        (".SILENT:", "fine\n", "ran"),
        ("MAKEFLAGS += --silent", "fine\n", "ran"),
        ("MAKEFLAGS += --no-builtin-rules", "fine\n", "ran"),
        ("ifdef X", "", "may have"),
        (".ONESHELL:", "fine\n", "may have"),
        ("ifeq ($(OS),Windows_NT)\nPY = python\nelse\nPY = python3\nendif", "fine\n", "ran"),
    ],
)
def test_a_makefile_can_leave_out_a_line_that_it_does_not_print(
    tmp_path: Path, line: str, output: str, verdict: str
) -> None:
    files = {"Makefile": f".PHONY: gen\n{line}\ngen:\n\t@python3 a.py\n"}
    assert _verdict(tmp_path, files, "make gen", output) == verdict


@pytest.mark.parametrize(
    ("line", "verdict"),
    [("", "ran"), (".DEFAULT_GOAL := lint", "did not"), (".DEFAULT_GOAL = gen", "ran")],
)
def test_a_makefile_says_what_make_alone_does(tmp_path: Path, line: str, verdict: str) -> None:
    gen, lint = "gen:\n\t@python3 a.py\n", "lint:\n\t@echo ok\n"
    files = {"Makefile": f"{line}\n.PHONY: gen lint\n{gen}{lint}"}
    assert _verdict(tmp_path, files, "make", "ok\n") == verdict
    files = {"Makefile": f".PHONY: gen lint\n{lint}{gen}"}
    assert _verdict(tmp_path, files, "make", "ok\n") == "did not"
    files = {"Makefile": f"ifdef CI\n{lint}endif\n{gen}"}
    assert _verdict(tmp_path, files, "make", "fine\n") == "may have"


def test_of_what_is_up_to_date_make_says_nothing_if_it_is_to_print_nothing(tmp_path: Path) -> None:
    files = {"Makefile": _MAKEFILE, "old": ""}
    assert _verdict(tmp_path, files, "make old", "fine\n") == "ran"
    assert _verdict(tmp_path, files, "make -s old", "") == "may have"
    files["Makefile"] = f".SILENT:\n{_MAKEFILE}"
    assert _verdict(tmp_path, files, "make old", "") == "may have"
    (tmp_path / "old").unlink()
    del files["old"]
    assert _verdict(tmp_path, files, "make old", "") == "ran"


@pytest.mark.parametrize("silent", [".SILENT:", "MAKEFLAGS += -s"])
def test_a_makefile_that_prints_nothing_hides_a_line(tmp_path: Path, silent: str) -> None:
    files = {"Makefile": f"{silent}\ngen: low\n\techo x\nlow:\n\tpython3 a.py\n"}
    assert _verdict(tmp_path, files, "make gen", "x\n") == "ran"
    assert _verdict(tmp_path, {**files, "low": ""}, "make gen", "x\n") == "may have"


@pytest.mark.parametrize(
    "text",
    [
        "RUN = python3 \\\n  a.py\n.PHONY: gen\ngen:\n\t@$(RUN)\n",
        ".PHONY: gen low\ngen: \\\n  low\n\t@echo x\nlow:\n\t@python3 a.py\n",
        ".PHONY: gen\ngen:\n\t@python3 \\\n\t  a.py\n",
    ],
    ids=["value", "need", "command"],
)
def test_a_line_of_a_makefile_may_go_on_in_the_next_one(tmp_path: Path, text: str) -> None:
    assert _verdict(tmp_path, {"Makefile": text}, "make gen", "fine\n") == "ran"


@pytest.mark.parametrize(
    ("command", "line"),
    [
        ("python3 $(X) c.py $(Y) --all", "python3  c.py  --all"),
        ("python3 $(FILE) --all", "python3 c.py --all"),
    ],
)
def test_a_printed_line_is_that_of_the_command_with_all_its_words(
    tmp_path: Path, command: str, line: str
) -> None:
    """``a.py`` failed, and ``make`` went on. The other line begins and ends like that one."""
    files = {"Makefile": f"FILE = c.py\ngen:\n\t-python3 a.py --all\n\t{command}\n"}
    failed = "python3 a.py --all\nmake: [Makefile:3: gen] Error 1 (ignored)\n"
    assert _verdict(tmp_path, files, "make gen", f"{failed}{line}\n") == "may have"


@pytest.mark.parametrize(
    ("text", "command", "output"),
    [
        # What it needs only if `X` is set, a line that `make -s` would not print, one that tells
        # what `make` did before, and the commands of one shell, of which `@` hides all.
        ("gen:\n\t@echo x\nifdef X\ngen: low\nendif\nlow:\n\t@python3 a.py", "gen", "x"),
        ("gen:\n\t@echo python3 a.py\nifdef X\n\tpython3 a.py\nendif", "-s gen", "python3 a.py"),
        ("old:\n\t@python3 a.py", "old", "python3 a.py\nmake: 'old' is up to date."),
        (".ONESHELL:\ngen:\n\t@echo x\n\tpython3 a.py", "gen", "x\nfine"),
    ],
    ids=["need", "silent", "idle", "one shell"],
)
def test_what_make_does_not_print_is_no_sure_run(
    tmp_path: Path, text: str, command: str, output: str
) -> None:
    files = {"Makefile": f".PHONY: gen low\n{text}\n", "old": ""}
    assert _verdict(tmp_path, files, f"cat log.txt; make {command}", f"{output}\n") == "may have"


def test_what_is_cut_off_may_hold_the_line(tmp_path: Path) -> None:
    said = "echo linted a.py\nlinted a.py\n"
    for cut, verdict in ((True, "ran"), (False, "did not")):
        files = {"Makefile": _MAKEFILE}
        assert _verdict(tmp_path, files, "make lint gen", said, truncated=cut) == verdict


def test_a_script_that_refused_its_words_says_nothing_of_the_next(tmp_path: Path) -> None:
    files = {"Makefile": "gen:\n\t@python3 b.py\n\t@python3 a.py\n"}
    usage = "usage: b.py [-h] x\nb.py: error: the following arguments are required: x\n"
    said = f"{usage}make: *** [Makefile:2: gen] Error 2\n"
    assert _verdict(tmp_path, files, "make gen", said, exit_code=2) == "may have"


def test_a_command_that_failed_ran_what_make_printed(tmp_path: Path) -> None:
    files = {"Makefile": "gen:\n\tpython3 b.py\n\tpython3 a.py\n\t@python3 a.py\n"}
    failed = "make: *** [Makefile:2: gen] Error 3\n"
    for output, verdict in (
        (f"python3 b.py\n{failed}", "may have"),  # it may have come to the last one
        (f"python3 b.py\npython3 a.py\n{failed}", "may have"),
    ):
        assert _verdict(tmp_path, files, "make gen", output, exit_code=2) == verdict
    files = {"Makefile": "gen:\n\tpython3 b.py\n\tpython3 a.py\n"}
    output = f"python3 b.py\n{failed}"
    assert _verdict(tmp_path, files, "make gen", output, exit_code=2) == "did not"
    files = {"Makefile": "gen:\n\tpython3 \\\n\t  b.py\n\tpython3 \\\n\t  a.py\n"}
    output = f"xpython3 \\\n  b.py\nxpython3 \\\n  a.py\n{failed}"  # `x` had no line end
    assert _verdict(tmp_path, files, "printf x; make gen", output, exit_code=2) == "may have"


def test_in_a_quiet_recipe_just_prints_what_an_at_sign_marks(tmp_path: Path) -> None:
    files = {"justfile": "@gen:\n    @python3 b.py\n    @python3 a.py\n    python3 a.py\n"}
    failed = "error: recipe `gen` failed on line 2 with exit code 3\n"
    output = f"python3 b.py\n{failed}"
    assert _verdict(tmp_path, files, "just gen", output, exit_code=3) == "may have"  # the last one
    files = {"justfile": files["justfile"].rsplit("    ", 1)[0]}
    assert _verdict(tmp_path, files, "just gen", output, exit_code=3) == "did not"


_SCRIPTS = {
    "gen": "python3 a.py",
    "check": "python3 a.py",
    "build": "python3 a.py",
    "lint": "echo linted a.py",
    "var": "python3 $X a.py",
    "all": "npm run gen && npm run lint",
    "soft": "npm run gen || true",
    "pretwo": "python3 a.py",
    "two": "echo two",
    "both": "npm-run-all gen lint",
    "each": "concurrently npm:gen npm:lint",
    "wild": "run-p g*",
}
_NPM = "\n> p@1.0.0 gen\n> python3 a.py\n\nfine\n"


@pytest.mark.parametrize(
    ("command", "output", "verdict"),
    [
        ("npm run gen", _NPM, "ran"),
        ("npm run-script gen", _NPM, "ran"),
        ("npm --prefix . run gen", _NPM, "ran"),
        ("cd src/deep && npm run gen", _NPM, "ran"),
        ("npm run gen -- --x 'a b'", _NPM.replace("a.py", "a.py --x a b"), "ran"),
        ("npm run gen -- -w 3", _NPM.replace("a.py", "a.py -w 3"), "ran"),
        ("npm run var -- -y", "\n> p var\n> python3 $X a.py -y\n\nfine\n", "may have"),
        ("npm -f run gen", _NPM, "ran"),
        ("npm.cmd run gen", _NPM, "ran"),
        ("npm run -s lint gen", "linted a.py gen\n", "did not"),
        ("npm run -s gen", "fine\n", "ran"),
        ("npm run gen | tail -1", "fine\n", "may have"),
        ("npm run gen > log.txt 2>&1", "", "ran"),
        ("npm run gen || true", _NPM, "may have"),  # it does not say that its command failed
        ("npm run gen &", "", "may have"),
        ("npm run all", "\n> p@1.0.0 all\n> npm run gen && npm run lint\n\n" + _NPM, "ran"),
        ("npm run all | tail -1", "linted a.py\n", "may have"),
        ("npm run all; ls", "\n> p all\n> npm run gen && npm run lint\n\n" + _NPM, "may have"),
        ("npm run soft", "\n> p@1.0.0 soft\n> npm run gen || true\n\n" + _NPM, "may have"),
        ("npm run two", _NPM.replace("gen", "pretwo") + "\n> p two\n> echo two\n\ntwo\n", "ran"),
        ("npm run two", "\n> p@1.0.0 two\n> echo two\n\ntwo\n", "did not"),
        ("npm run -s two", "two\n", "may have"),
        ("npm run -s all", "fine\nlinted a.py\n", "ran"),  # those in it are silent too
        ("npm run both", "\n> p both\n> npm-run-all gen lint\n\n" + _NPM, "may have"),
        ("npm run -s both", "fine\n", "may have"),
        ("npm run each", "[0] \n[0] > p@1.0.0 gen\n[0] > python3 a.py\n[0] \n", "may have"),
        ("npm run wild", "\n> p wild\n> run-p g*\n\n" + _NPM, "may have"),
        ("npm run lint", "\n> p@1.0.0 lint\n> echo linted a.py\n\nlinted a.py\n", "did not"),
        ("npm run", "Scripts available:\n  gen\n    python3 a.py\n", "did not"),
        ("npm install", "added 3 packages\n", "did not"),
        ("npm run gen -w other", _NPM, "did not"),
        ("npm run gen --workspace=other", _NPM, "did not"),
        ("npm run other", "npm error Missing script\n", "did not"),
        ("pnpm gen", _NPM.replace("gen", "gen /w"), "ran"),
        ("pnpm --filter other gen", _NPM, "did not"),
        ("pnpm gen 2>&1 | cat", _NPM, "ran"),
        ("pnpm gen 2>&1 | cat", _NPM.replace("fine", " ELIFECYCLE  Command failed"), "may have"),
        (
            "pnpm gen | cat",
            _NPM.replace("fine", "\u2009ELIFECYCLE\u2009 Command failed"),
            "may have",
        ),
        ("pnpm gen | cat", _NPM.replace("fine\n", "fine ELIFECYCLE  Command failed"), "may have"),
        ("pnpm gen | cat", _NPM.replace("a.py\n", "a.pyfine\n\n"), "ran"),
        ("pnpm -s gen 2>&1 | cat", "fine\n", "may have"),
        ("yarn gen", "yarn run v1.22.22\n$ python3 a.py\nfine\nDone in 0.05s.\n", "ran"),
        ("yarn gen || true", "yarn run v1.22.22\n$ python3 a.py\nfine\nDone in 0.05s.\n", "ran"),
        (
            "yarn gen || true",
            "yarn run v1.22.22\n$ python3 a.py\nerror Command failed with exit code 3.\n",
            "may have",
        ),
        ("yarn run gen", "fine\n", "ran"),  # a newer one, which says nothing
        ("yarn run gen || true", "fine\n", "may have"),
        ("yarn check", "yarn check v1.22.22\nsuccess Folder in sync.\n", "did not"),  # its own
        ("bun build", "Bundled 1 module\n", "did not"),
        ("yarn", "Done in 0.05s.\n", "did not"),
        ("yarn workspace other gen", "$ python3 a.py\n", "did not"),
        ("bun run gen", "$ python3 a.py\nfine\n", "ran"),
        ("bun --cwd . run gen", "$ python3 a.py\nfine\n", "ran"),
        ("bun run gen || true", "$ python3 a.py\nfine\n", "ran"),
        (
            "bun run gen || true",
            '$ python3 a.py\nerror: script "gen" exited with code 3\n',
            "may have",
        ),
    ],
)
def test_npm_and_its_like_run_what_their_file_says(
    tmp_path: Path, command: str, output: str, verdict: str
) -> None:
    files = {"package.json": json.dumps({"name": "p", "scripts": _SCRIPTS})}
    assert _verdict(tmp_path, files, command, output) == verdict


def test_a_newer_yarn_runs_no_task_before_or_behind_another(tmp_path: Path) -> None:
    scripts = {"pregen": "python3 a.py", "gen": "echo x", "postgen": "python3 a.py"}
    files = {"package.json": json.dumps({"scripts": scripts})}
    assert _verdict(tmp_path, files, "yarn gen", "x\n") == "did not"


_JUST = """
py := "python3"
gen arg="x" url="a:b":
    {{py}} a.py {{arg}}
quiet:
    @python3 a.py
@silent:
    python3 a.py
two: gen
    echo both
low: quiet
    echo low
lint:
    echo linted a.py
say word:
    echo {{word}}
told *args:
    echo told
given *args:
    python3 a.py {{args}}
script:
    #!/usr/bin/env bash
    python3 a.py
[windows]
here:
    @python3 a.py
[linux]
here:
    @echo here
last:
    @python3 a.py
"""
_POE = """
[tool.poe.tasks]
gen = "python3 a.py"
lint = "echo linted a.py"
both = ["lint", "gen"]
long = { cmd = "python3 a.py --x", help = "Run it" }
told = { cmd = "echo x", help = "python3 a.py" }
some = { control = "x", switch = [{ case = 1, cmd = "echo 1" }, { cmd = "python3 a.py" }] }
steps = { sequence = [{ cmd = "echo x" }, { ref = "gen" }, { shell = "python3 b.py" }] }
"""


@pytest.mark.parametrize(
    ("command", "output", "verdict"),
    [
        ("just gen", "python3 a.py x\nfine\n", "ran"),
        ("just gen y", "python3 a.py y\nfine\n", "ran"),
        ("just quiet", "fine\n", "ran"),
        ("just silent", "fine\n", "ran"),
        ("just silent > log.txt", "", "ran"),
        ("just -q two", "both\n", "ran"),
        ("just two", "python3 a.py x\nfine\necho both\nboth\n", "ran"),
        ("just low", "echo low\nlow\n", "ran"),
        ("just lint", "echo linted a.py\nlinted a.py\n", "did not"),
        ("just given", "python3 a.py \nfine\n", "ran"),  # what it is given is no other task
        ("just told", "echo told\ntold\n", "did not"),
        ("just script", "fine\n", "may have"),
        ("just here", "here\n", "may have"),
        ("just last", "fine\n", "ran"),
        ("just say hi", "echo hi\nhi\n", "did not"),
        ("cd sub/deep && just gen", "python3 a.py x\nfine\n", "ran"),
        ("cd sub && just -f ../justfile gen", "python3 a.py x\nfine\n", "ran"),
        ("just --justfile=justfile gen", "python3 a.py x\nfine\n", "ran"),
        ("just gen || true", "python3 a.py x\nfine\n", "ran"),
        (
            "just gen || true",
            "python3 a.py x\nerror: recipe `gen` failed on line 4 with exit code 3\n",
            "may have",
        ),
        ("just -n gen", "python3 a.py x\n", "did not"),
        (
            "just gne",
            "error: justfile does not contain recipe `gne`\nDid you mean `gen`?\n",
            "did not",
        ),
        ("just -s gen", "gen:\n    python3 a.py\n", "did not"),
        ("just --list", "Available recipes:\n    gen\n", "did not"),
        ("poe gen", "Poe => python3 a.py\nfine\n", "ran"),
        ("uv run poe gen", "Poe => python3 a.py\nfine\n", "ran"),
        ("poe -q gen", "fine\n", "ran"),
        ("poe both", "Poe => echo linted a.py\nlinted a.py\nPoe => python3 a.py\n", "ran"),
        ("poe both | tail -1", "fine\n", "may have"),
        ("poe gen || true", "Poe => python3 a.py\nfine\n", "may have"),
        ("poe long", "Poe => python3 a.py --x\nfine\n", "ran"),
        ("poe lint", "Poe => echo linted a.py\nlinted a.py\n", "did not"),
        ("poe told", "Poe => echo x\nx\n", "did not"),
        ("poe -q told", "x\n", "did not"),
        ("poe some", "Poe => echo 1\n1\n", "did not"),
        ("poe some", "Poe => python3 a.py\nfine\n", "ran"),
        ("poe steps", "Poe => echo x\nx\nPoe => python3 a.py\nPoe => python3 b.py\n", "ran"),
        ("cd sub/deep && poe gen", "Poe => python3 a.py\nfine\n", "ran"),
        ("poe -d gen", "Poe => python3 a.py\n", "did not"),
        ("deno task gen", "Task gen python3 a.py\nfine\n", "ran"),
        ("deno task gen || true", "Task gen python3 a.py\nfine\n", "may have"),
        ("deno task lint", "Task lint echo linted a.py\nlinted a.py\n", "did not"),
    ],
)
def test_so_do_others(tmp_path: Path, command: str, output: str, verdict: str) -> None:
    tasks = {"gen": "python3 a.py", "lint": {"command": "echo linted a.py"}}
    files = {"justfile": _JUST, "pyproject.toml": _POE, "deno.json": json.dumps({"tasks": tasks})}
    assert _verdict(tmp_path, {**files, "sub/deep/x": ""}, command, output) == verdict


@pytest.mark.parametrize("line", ["cwd = 'x'", "ignore_fail = true"])
def test_poe_may_run_it_elsewhere_or_go_on_behind_it(tmp_path: Path, line: str) -> None:
    files = {"pyproject.toml": f"[tool.poe.tasks.gen]\nsequence = ['python3 a.py']\n{line}\n"}
    output = "Poe => python3 a.py\nfine\n"
    assert _verdict(tmp_path, files, "poe gen", output) == "may have"


@pytest.mark.parametrize("line", ["set working-directory := 'x'", "[working-directory: 'x']"])
def test_so_may_just(tmp_path: Path, line: str) -> None:
    files = {"justfile": f"{line}\ngen:\n    python3 a.py\n"}
    assert _verdict(tmp_path, files, "just gen", "python3 a.py\nfine\n") == "may have"


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", '{"scripts": []}', '{"scripts": {"gen": 1}}', '{"scripts": ' + "[" * 200_000],
    ids=lambda text: text[:20] or "nothing",
)
def test_a_file_that_makes_no_sense_tells_nothing(tmp_path: Path, text: str) -> None:
    assert _verdict(tmp_path, {"package.json": text}, "npm run gen", _NPM) == "did not"


def test_a_task_in_a_script_and_a_file_that_the_command_writes(tmp_path: Path) -> None:
    (tmp_path / "ci.sh").write_text("set -e\nmake gen\necho ok\n", encoding="utf-8")
    makefile = "gen:\n\tpython3 a.py\n"
    for command in ("bash ci.sh", f"cat > Makefile <<'E'\n{makefile}E\nmake gen"):
        assert _verdict(tmp_path, {"Makefile": makefile}, command, _RAN) == "ran"
    for command in ("make -s gen", "make gen > log"):  # nothing shows it
        (tmp_path / "ci.sh").write_text(f"{command}\n", encoding="utf-8")
        assert _verdict(tmp_path, {"Makefile": makefile}, "bash ci.sh", "") == "ran"
        (tmp_path / "ci.sh").write_text(f"{command}\necho ok\n", encoding="utf-8")
        assert _verdict(tmp_path, {"Makefile": makefile}, "bash ci.sh", "ok\n") == "may have"


def test_a_task_that_runs_itself_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = []

    def count(*args: Any, **asked: Any) -> Ran | None:
        read.append(args)
        return what_it_ran(*args, **asked)

    monkeypatch.setattr(recipe, "what_it_ran", count)
    scripts = {name: " && ".join(f"npm run {other}" for other in "abcdefgh") for name in "abcdefgh"}
    files = {"package.json": json.dumps({"scripts": scripts})}
    assert _verdict(tmp_path, files, "npm run a > log.txt", "") == "did not"
    assert len(read) == 50


@pytest.mark.parametrize(
    ("makefile", "output"),
    [
        ("one:\n\t@{0}\ntwo:\n\t@{1}\n.DEFAULT_GOAL = one two\n", ""),
        ("all:\n\t$(MAKE) low\n\t{1}\nlow:\n\t{0}\n", "make low\n{0}\n{1}\n"),
        ("all: one two\none:\n\t{0}\ntwo:\n\t{1}\n", "{0}\n{1}\n"),
        ("all: one two\none:\n\t@{0}\ntwo:\n\t@{1}\n", ""),
        ("all: one\n\t@{1}\none:\n\t@{0}\n", ""),
        ("all:\n\t{0}\n\t@{1}\n", "{0}\n"),
        ("all:\n\t@{0}\n\t{1}\n", "{1}\n"),
        ("all: two one\none:\n\t{0}\ntwo: one\n\t{1}\n", "{0}\n{1}\n"),
    ],
)
def test_the_commands_stand_in_the_order_in_which_they_ran(
    tmp_path: Path, makefile: str, output: str
) -> None:
    """A copy behind the run is another script. One in front of it is the script that ran."""
    change, run = "cp b.py a.py", "python3 a.py"
    for i, (*order, ran) in enumerate(((change, run, True), (run, change, False))):
        files = {"Makefile": makefile.format(*order), "b.py": "y = 2\n"}
        cursor = _after(tmp_path / str(i), files, "make", output.format(*order), leaves="y = 2\n")
        assert cursor.verified is ran


def test_two_tasks_can_hold_the_same_command(tmp_path: Path) -> None:
    run, change = "python3 a.py", "cp b.py a.py"
    makefile = f"all: one two\none:\n\t{run}\n\t{change}\ntwo:\n\t{run}\n"
    said = f"{run}\n{change}\n{run}\n"
    files = {"Makefile": makefile, "b.py": "y = 2\n"}
    assert _after(tmp_path, files, "make", said, leaves="y = 2\n").verified


@pytest.mark.parametrize(
    ("recipe", "output", "verdict"),
    [
        ("pytest -q", "3 passed in 0.10s", "ran"),
        ("pytest -q || true", "1 failed, 2 passed in 0.10s", "did not"),
        ("pytest -q || true", "3 passed in 0.10s", "ran"),
        ("-pytest -q", "1 failed, 2 passed in 0.10s", "did not"),
        ("pytest --collect-only", "3 tests collected in 0.10s", "did not"),
        ("jest --passWithNoTests", "No tests found, exiting with code 0", "did not"),
    ],
)
def test_a_suite_behind_a_task_counts_as_in_the_command(
    tmp_path: Path, recipe: str, output: str, verdict: str
) -> None:
    files = {"Makefile": f"test:\n\t{recipe}\n"}
    said = f"{recipe.lstrip('-')}\n{output}\n"
    assert _verdict(tmp_path, files, "make test", said) == verdict


def test_a_suite_that_a_task_narrows_is_not_the_whole(tmp_path: Path) -> None:
    files = {
        "Makefile": "check:\n\tpytest -q tests/test_b.py\n",
        "package.json": json.dumps({"scripts": {"test": "jest tests/b.test.js"}}),
    }
    said = "pytest -q tests/test_b.py\n3 passed in 0.10s\n"
    cursor = _after(tmp_path, files, "make check", said)
    assert (cursor.verified, cursor.suite_scoped_only) == (True, True)
    said = "\n> p@1.0.0 test\n> jest tests/b.test.js\n\nTests: 3 passed, 3 total\n"
    cursor = _after(tmp_path, files, "npm test", said)
    assert (cursor.verified, cursor.suite_scoped_only) == (True, False)


# ── whole turns ──────────────────────────────────────────────────────────────────

_NO_MAKE = sys.platform == "win32" or shutil.which("make") is None


@pytest.fixture(params=["poe", pytest.param("make", marks=pytest.mark.skipif(_NO_MAKE, reason=""))])
def runner(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(params=[False, True], ids=["buffered", "streamed"])
def turn(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Turn:
    folder = os.path.dirname(sys.executable)
    monkeypatch.setenv("PATH", os.pathsep.join([folder, os.environ["PATH"]]))
    turn = _Turn(tmp_path, request.param)
    tasks = "[tool.poe.tasks]\ngen = 'python a.py'\nlint = 'python -m tabnanny a.py'\n"
    turn.old("pyproject.toml", tasks)
    turn.old("Makefile", "gen:\n\tpython a.py\nlint:\n\tpython -m tabnanny a.py\n")
    return turn


@pytest.mark.parametrize("line", ["{} gen", "cd . && {} gen", "{} -s gen"])
def test_a_script_that_a_task_ran_is_not_run_again(turn: _Turn, runner: str, line: str) -> None:
    line = line.format(runner).replace("poe -s", "poe -q")
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(line)) == ("completed", "a")


def test_nor_is_one_that_a_task_ran_in_the_background(turn: _Turn, runner: str) -> None:
    call = turn.sh(f"{runner} gen", run_in_background=True)
    assert turn.play(turn.write("a.py", turn.good()), call) == ("completed", "a")


def test_of_a_lost_exit_status_the_runner_may_tell(turn: _Turn, runner: str) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh(f"{runner} gen 2>&1 | tail -5")
    assert turn.play(*calls) == ("completed" if runner == "make" else "recipe_stalled", "a")


@pytest.mark.parametrize("line", ["{} gen", "{} gen || true", "{} gen | tail -1", "{} gen & wait"])
def test_one_that_failed_in_a_task_holds_the_turn(turn: _Turn, runner: str, line: str) -> None:
    call = turn.sh(line.format(runner))
    assert turn.play(turn.write("a.py", turn.quiet()), call) == ("recipe_stalled", "a")
    assert "a.py" in turn.asked[0]


def test_one_that_no_task_ran_is_run(turn: _Turn, runner: str) -> None:
    lint = turn.sh(f"{runner} lint")
    assert turn.play(turn.write("a.py", turn.good()), lint) == ("completed", "a")
    turn.log.unlink()
    assert turn.play(turn.write("a.py", turn.quiet()), lint) == ("recipe_stalled", "a")


def test_a_change_behind_the_task_is_run_again(turn: _Turn, runner: str) -> None:
    first, ran, then = turn.good(), turn.sh(f"{runner} gen"), turn.quiet("b")
    calls = turn.write("a.py", first), ran, turn.write("a.py", then)
    assert turn.play(*calls) == ("recipe_stalled", "ab")
