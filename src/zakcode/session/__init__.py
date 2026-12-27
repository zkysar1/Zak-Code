"""Conversation state, and the small workspace files that reach a running agent.

:mod:`~zakcode.session.store` holds a session's message history, usage and plan and defines the
on-disk session format; its two types are re-exported here. The other modules:

* :mod:`~zakcode.session.say_inbox` — ``.say``, ``.nudge``, ``.interrupt``, ``.busy`` and
  ``.served`` in the workspace root
* :mod:`~zakcode.session.observation_inbox` — what the vessel perceives (``.observation``)
* :mod:`~zakcode.session.status_file` — what this process is doing, for an outside observer
* :mod:`~zakcode.session.framework_agents` — the agents a new chat can start, where the workspace's
  settings declare no ``conversationStarters``
* :mod:`~zakcode.session.atomic_write` — publishing a file in one step
"""

from zakcode.session.store import Session, SessionStore

__all__ = ["Session", "SessionStore"]
