"""The framework agents a new chat offers to start, where the settings declare no offer (ADR-0351).

An agent is a directory under ``agents/`` holding a ``self.md``, offered only where the workspace
holds the framework's start skill, since that is what the offer runs. What the workspace's own
settings declare takes this offer's place (ADR-0473). Hermetic: tmp dirs only.
"""

from __future__ import annotations

from pathlib import Path

from tests.test_conversation_starters import KIM, offering, prompts
from zakcode.conversation_starters import Starter, conversation_starters
from zakcode.session.framework_agents import START_SKILL, startable_agents


def mind(root: Path, *agents: str) -> Path:
    """A workspace holding the framework's start skill and, per name, an agent with a self.md."""
    (root / START_SKILL).parent.mkdir(parents=True)
    (root / START_SKILL).write_text("---\nname: start\n---\n", encoding="utf-8")
    for name in agents:
        (root / "agents" / name).mkdir(parents=True)
        (root / "agents" / name / "self.md").write_text(f"# {name}\n", encoding="utf-8")
    return root


def test_each_agent_with_a_self_md_is_offered_by_name(tmp_path: Path) -> None:
    root = mind(tmp_path, "scout", "keeper")
    (root / "agents" / "half-made" / "session").mkdir(parents=True)  # no self.md: not an agent
    (root / "agents" / "README.md").write_text("the agents live here\n", encoding="utf-8")
    assert startable_agents(root) == ["keeper", "scout"]


def test_without_the_start_skill_nothing_is_offered(tmp_path: Path) -> None:
    root = mind(tmp_path, "scout")
    (root / START_SKILL).unlink()
    assert startable_agents(root) == []


def test_a_framework_with_no_agent_yet_offers_none(tmp_path: Path) -> None:
    assert startable_agents(mind(tmp_path)) == []
    assert startable_agents(tmp_path / "no-such-workspace") == []
    assert conversation_starters(tmp_path) is None


def test_a_name_that_cannot_stand_in_a_start_line_is_not_offered(tmp_path: Path) -> None:
    root = mind(tmp_path, "scout", "two words", "-flag", ".hidden")
    assert startable_agents(root) == ["scout"]


def test_a_new_chat_offers_to_start_each_agent_in_assistant_mode(tmp_path: Path) -> None:
    offer = conversation_starters(mind(tmp_path, "scout", "keeper"))
    assert offer is not None
    assert offer.title == "Start an agent before you ask anything"
    assert "answered without the agent" in " ".join(offer.text)
    assert offer.starters == (
        Starter("Start keeper in assistant mode", "/start keeper --mode assistant"),
        Starter("Start scout in assistant mode", "/start scout --mode assistant"),
    )


def test_what_the_settings_declare_takes_this_offer_s_place(tmp_path: Path) -> None:
    root = mind(tmp_path, "scout")
    assert prompts(root) == ["/start scout --mode assistant"]
    assert prompts(offering(root, {"starters": [KIM]})) == ["/review-as kim"]
    assert prompts(offering(root, {"starters": []})) == []  # and an empty list turns it off
