# FORK-FILE discord-actions
"""Native schema -> model dispatcher -> urllib REST acceptance, without live Discord."""
import io
import json
import socket
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from types import SimpleNamespace

import pytest


@pytest.fixture
def discord_runtime(monkeypatch):
    # Install denial before any product imports; canonical runs also deny at startup.
    def deny(*args, **kwargs):
        raise AssertionError("actual network/DNS denied")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    calls = []
    replies = []

    def transport(req, **kwargs):
        if req.full_url.endswith('/applications/@me'):
            payload = {"flags": (1 << 14) | (1 << 18)}
        else:
            calls.append((req.get_method(), req.full_url, req.get_header('Authorization'),
                          json.loads(req.data) if req.data else None))
            assert replies, f"Unexpected REST request: {calls[-1]}"
            payload = replies.pop(0)
            if isinstance(payload, Exception):
                raise payload
        response = io.BytesIO(json.dumps(payload).encode())
        response.status = 200
        return response

    monkeypatch.setattr(urllib.request, 'urlopen', transport)
    from agent import secret_scope
    from gateway.session_context import set_session_vars, clear_session_vars
    from hermes_constants import get_hermes_home
    import model_tools
    from tools.registry import invalidate_check_fn_cache

    home = get_hermes_home()
    config = home / 'config.yaml'
    config.write_text('tools:\n  tool_search:\n    enabled: "off"\n')
    monkeypatch.setenv('DISCORD_BOT_TOKEN', 'fixture-process-token')
    secret_scope.set_multiplex_active(True)
    tokens = set_session_vars(platform='discord', chat_id='111', thread_id='112',
                              user_id='113', scope_id='114', session_id='fixture-session')

    @contextmanager
    def profile(secrets):
        token = secret_scope.set_secret_scope(secrets)
        invalidate_check_fn_cache()
        model_tools._clear_tool_defs_cache()
        try:
            yield
        finally:
            secret_scope.reset_secret_scope(token)
            invalidate_check_fn_cache()
            model_tools._clear_tool_defs_cache()

    def schemas():
        return {d['function']['name']: d['function'] for d in model_tools.get_tool_definitions(
            enabled_toolsets=['discord', 'discord_admin'], quiet_mode=True)}

    def dispatch(tool, **args):
        return json.loads(model_tools.handle_function_call(tool, args, session_id='fixture-session',
                          enabled_toolsets=['discord', 'discord_admin']))

    with profile({'DISCORD_BOT_TOKEN': 'fixture-profile-token', 'DISCORD_ALLOWED_USERS': '113'}):
        try:
            yield schemas, dispatch, calls, replies, config, profile
        finally:
            for thread in threading.enumerate():
                if thread.name == 'discord-caps-detect':
                    thread.join(timeout=5)
                    assert not thread.is_alive()
            clear_session_vars(tokens)
            secret_scope.set_multiplex_active(False)


@pytest.mark.parametrize('anchor', [None, '222'])
@pytest.mark.parametrize('archive', [None, 60, 1440, 4320, 10080])
def test_create_native_arguments(discord_runtime, anchor, archive):
    schemas, dispatch, calls, replies, _, _ = discord_runtime
    schema = schemas()['discord']
    assert 'create_thread' in schema['parameters']['properties']['action']['enum']
    args = dict(action='create_thread', channel_id='221', name='Created thread')
    if anchor is not None:
        args['message_id'] = anchor
    if archive is not None:
        args['auto_archive_duration'] = archive
    replies.append({'id': '223', 'name': 'Created thread'})
    result = dispatch('discord', **args)
    assert result == {'success': True, 'thread_id': '223', 'name': 'Created thread'}
    path = '/channels/221/messages/222/threads' if anchor else '/channels/221/threads'
    body = {'name': args['name'], 'auto_archive_duration': archive if archive is not None else 1440}
    if not anchor:
        body['type'] = 11
    assert calls == [('POST', 'https://discord.com/api/v10' + path, 'Bot fixture-profile-token', body)]


@pytest.mark.parametrize('thread_type', [10, 11, 12])
def test_rename_native_dispatch(discord_runtime, thread_type):
    schemas, dispatch, calls, replies, _, _ = discord_runtime
    definitions = schemas()
    assert 'rename_thread' in definitions['discord_admin']['parameters']['properties']['action']['enum']
    assert 'rename_thread' not in definitions['discord']['parameters']['properties']['action']['enum']
    replies.extend([{'id': '333', 'type': thread_type}, {'id': '333', 'name': 'Renamed thread'}])
    result = dispatch('discord_admin', action='rename_thread', channel_id='333', name='Renamed thread')
    assert result == {'success': True, 'thread_id': '333', 'name': 'Renamed thread'}
    assert calls == [('GET', 'https://discord.com/api/v10/channels/333', 'Bot fixture-profile-token', None),
                     ('PATCH', 'https://discord.com/api/v10/channels/333', 'Bot fixture-profile-token', {'name': 'Renamed thread'})]


@pytest.mark.parametrize('args', [dict(name=''), dict(name='   '), dict(name='x' * 101),
                                 dict(name=['invalid']), dict(channel_id='../444'),
                                 dict(channel_id='abc'), dict(channel_id='0'), dict(channel_id=None)])
def test_rename_invalid_arguments(discord_runtime, args):
    _, dispatch, calls, _, _, _ = discord_runtime
    result = dispatch('discord_admin', **dict(dict(action='rename_thread', channel_id='333', name='valid'), **args))
    assert 'error' in result
    assert 'Unknown action' not in result['error']
    assert calls == []


@pytest.mark.parametrize('channel_type', [0, 2, 4, 5, 15, 16, None])
def test_rename_refuses_nonthread(discord_runtime, channel_type):
    _, dispatch, calls, replies, _, _ = discord_runtime
    replies.append({'id': '333', 'type': channel_type})
    result = dispatch('discord_admin', action='rename_thread', channel_id='333', name='valid')
    assert 'thread' in result['error'].lower()
    assert [call[0] for call in calls] == ['GET']


@pytest.mark.parametrize('method', ['GET', 'PATCH'])
@pytest.mark.parametrize('status', [403, 404, 429, 500])
def test_rename_http_errors(discord_runtime, method, status):
    _, dispatch, calls, replies, _, _ = discord_runtime
    if method == 'PATCH':
        replies.append({'id': '333', 'type': 11})
    replies.append(urllib.error.HTTPError('https://discord.com/api/v10/channels/333', status,
                                        'fixture failure', {}, io.BytesIO(b'{"message":"fixture denial"}')))
    result = dispatch('discord_admin', action='rename_thread', channel_id='333', name='valid')
    assert str(status) in result['error']
    assert 'fixture denial' in result['error']
    assert calls[-1][0] == method
    if status == 403:
        assert 'MANAGE_THREADS' in result['error']


def test_config_and_scoped_credentials(discord_runtime):
    schemas, dispatch, calls, replies, config, profile = discord_runtime
    assert 'rename_thread' in schemas()['discord_admin']['parameters']['properties']['action']['enum']
    config.write_text('discord:\n  server_actions: [create_thread]\ntools:\n  tool_search:\n    enabled: "off"\n')
    result = dispatch('discord_admin', action='rename_thread', channel_id='333', name='valid')
    assert 'disabled by config' in result['error']
    assert calls == []
    with profile({'DISCORD_BOT_TOKEN': 'fixture-other-profile'}):
        assert 'discord_admin' not in schemas()
        replies.append({'id': '444', 'name': 'Other profile'})
        assert dispatch('discord', action='create_thread', channel_id='221', name='Other profile')['thread_id'] == '444'
        assert calls[-1][2] == 'Bot fixture-other-profile'
    with profile({}):
        assert schemas() == {}
        before = len(calls)
        assert 'not configured' in dispatch('discord', action='create_thread', channel_id='221', name='No token')['error']
        assert len(calls) == before


@pytest.mark.parametrize('name', ['x', 'x' * 100, 'Thread café'])
def test_rename_name_boundaries(discord_runtime, name):
    _, dispatch, calls, replies, _, _ = discord_runtime
    replies.extend([{'id': '333', 'type': 11}, {'id': '333', 'name': name}])
    assert dispatch('discord_admin', action='rename_thread', channel_id='333', name=name)['name'] == name
    assert calls[-1][3] == {'name': name}


def test_native_user_allowlist_gate(discord_runtime, monkeypatch):
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    _, dispatch, calls, replies, _, _ = discord_runtime
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '113')
    adapter = DiscordAdapter(PlatformConfig())
    adapter._allowed_user_ids = adapter._get_allowed_users()
    # Ingress authorization belongs to the adapter, not the REST action handler.
    denied = SimpleNamespace(user=SimpleNamespace(id=999), guild=None, channel=None, channel_id=None)
    allowed = SimpleNamespace(user=SimpleNamespace(id=113), guild=None, channel=None, channel_id=None)
    assert adapter._evaluate_slash_authorization(denied)[0] is False
    assert calls == []
    assert adapter._evaluate_slash_authorization(allowed)[0] is True
    replies.extend([{'id': '333', 'type': 11}, {'id': '333', 'name': 'Allowed'}])
    assert dispatch('discord_admin', action='rename_thread', channel_id='333', name='Allowed')['success'] is True
