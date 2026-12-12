# FORK-FILE gateway-human-turn-unarchive
"""A person's message in a closed Discord thread brings its archived session back.

Closing a thread runs ``hermes sessions archive --chat-id <thread>``, a deliberate archive. The next
message in that thread resumes the same session, so the session must show in the lists again.
Turns that Hermes injects itself (internal=True) must leave the archive alone.
"""

import pytest

from tests.gateway.test_automation_compression_media import _admit_human, _discord_owner


async def _archived_thread_session(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent

    runner, _adapter, authority, source = await _discord_owner(tmp_path, monkeypatch)
    receipt = await _admit_human(runner, authority, MessageEvent(text='first', source=source, message_id='m1'))
    sid = receipt.ref.session_id
    store = runner.persistence
    assert store.sessions.set_archived(sid, True).changed
    assert store.sessions.get(sid).archived
    return runner, store, source, sid


def _listed_ids(store):
    from persistence.conversation.sessions import SessionQuery, SessionWindow

    return {e.session.session_id for e in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))}


@pytest.mark.asyncio
async def test_human_message_unarchives_the_resumed_session(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent

    runner, store, source, sid = await _archived_thread_session(tmp_path, monkeypatch)
    assert sid not in _listed_ids(store)

    resolved = await runner._hmwa_resolve_session(MessageEvent(text='back again', source=source, message_id='m2'), source)

    assert resolved is not None and resolved[1].session_id == sid
    assert not store.sessions.get(sid).archived
    assert sid in _listed_ids(store)


@pytest.mark.asyncio
async def test_human_message_unarchives_a_compressed_thread_lineage(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_messages

    runner, _adapter, authority, source = await _discord_owner(tmp_path, monkeypatch)
    receipt = await _admit_human(runner, authority, MessageEvent(text='first', source=source, message_id='m1'))
    root = receipt.ref.session_id
    store = runner.persistence
    seed_messages(store, root, {'role': 'user', 'content': 'first'})
    child = root + '-child'
    store.lineage.publish_compression_child(root, CompressionChild(session_id=child, source='discord'),
                                            [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                            require_compression_lease=False)
    key = runner.session_store._generate_session_key(source)
    assert runner.session_store.advance_compression_session(key, root, child) is not None
    assert store.sessions.set_archived(child, True).changed
    assert store.sessions.get(root).archived and store.sessions.get(child).archived

    resolved = await runner._hmwa_resolve_session(MessageEvent(text='back again', source=source, message_id='m2'), source)

    assert resolved is not None and resolved[1].session_id == child
    assert not store.sessions.get(root).archived
    assert not store.sessions.get(child).archived
    assert child in _listed_ids(store)


@pytest.mark.asyncio
async def test_internal_turn_leaves_the_archive_alone(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent

    runner, store, source, sid = await _archived_thread_session(tmp_path, monkeypatch)

    resolved = await runner._hmwa_resolve_session(
        MessageEvent(text='[process finished]', source=source, internal=True), source)

    assert resolved is not None and resolved[1].session_id == sid
    assert store.sessions.get(sid).archived
    assert sid not in _listed_ids(store)


@pytest.mark.asyncio
async def test_unarchived_session_is_not_rewritten(tmp_path, monkeypatch):
    from gateway.platforms.event import MessageEvent

    runner, _adapter, authority, source = await _discord_owner(tmp_path, monkeypatch)
    receipt = await _admit_human(runner, authority, MessageEvent(text='first', source=source, message_id='m1'))
    store = runner.persistence
    writes = []
    original = store.sessions.set_archived
    monkeypatch.setattr(store.sessions, 'set_archived', lambda *a, **k: writes.append(a) or original(*a, **k))

    await runner._hmwa_resolve_session(MessageEvent(text='next', source=source, message_id='m2'), source)

    assert not store.sessions.get(receipt.ref.session_id).archived
    assert writes == []
