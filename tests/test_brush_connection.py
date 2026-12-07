import asyncio
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

from brush_agent import brush_auth, brush_files, mcp_client
from brush_agent.cli import main
from brush_agent.visual_bench import write_starter_cube


def test_brush_browser_callback_accepts_matching_state(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    opened = []
    monkeypatch.setattr(brush_auth.webbrowser, "open", lambda url: opened.append(url) or True)

    async def login():
        with brush_auth.brush_oauth("https://brush.example/mcp") as auth:
            redirect = str(auth.context.client_metadata.redirect_uris[0])
            url = "https://brush.example/authorize?state=ours"
            await auth.context.redirect_handler(url)
            callback = asyncio.create_task(auth.context.callback_handler())
            async with httpx.AsyncClient(trust_env=False) as http:
                wrong = await http.get(redirect, params={"state": "other", "code": "wrong"})
                assert wrong.status_code == 400
                good = await http.get(redirect, params={"state": "ours", "code": "fixture"})
                assert good.status_code == 200
            assert await callback == ("fixture", "ours")
        assert opened == [url]

    asyncio.run(login())


def test_new_session_refreshes_saved_login_at_discovered_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    origin = "https://brush.example"
    url = origin + "/mcp"
    store = brush_auth.BrushTokenStore(url)

    def endpoint(request):
        if request.url.path == "/oauth/token":
            assert parse_qs(request.content.decode())["refresh_token"] == ["fixture-refresh"]
            return httpx.Response(
                200, json={"access_token": "renewed", "token_type": "Bearer", "expires_in": 3600}
            )
        assert str(request.url) == url and request.headers["Authorization"] == "Bearer renewed"
        return httpx.Response(200)

    async def verify():
        await store.set_tokens(
            OAuthToken(access_token="expired", refresh_token="fixture-refresh", expires_in=0)
        )
        await store.set_client_info(
            OAuthClientInformationFull(client_id="test", token_endpoint_auth_method="none",
                                       redirect_uris=["http://127.0.0.1:12345/callback"])
        )
        store.save(
            "discovery.json",
            OAuthMetadata(
                issuer=origin,
                authorization_endpoint=origin + "/oauth/authorize",
                token_endpoint=origin + "/oauth/token",
                response_types_supported=["code"],
            ),
        )
        with brush_auth.brush_oauth(url) as auth:
            async with httpx.AsyncClient(auth=auth, transport=httpx.MockTransport(endpoint)) as client:
                assert (await client.post(url)).status_code == 200
        assert (await store.get_tokens()).access_token == "renewed"
        assert await brush_auth.BrushTokenStore(origin + "/other").get_tokens() is None

    asyncio.run(verify())


def test_brush_signed_file_round_trip_preserves_etag_and_destination(tmp_path, monkeypatch):
    src = tmp_path / "model.glb"
    write_starter_cube(src)
    body = src.read_bytes()
    etag = 'W/"revision"'
    calls = []

    class Brush:
        async def call(self, name, args, *, vision):
            calls.append(name)
            if name == "brush/get_model_download_url":
                assert args == {"scan_id": "room", "format": "glb", "flatten": False}
                return json.dumps({"url": "https://storage.example/file", "etag": etag}), []
            if name == "brush/prepare_model_upload":
                return json.dumps(
                    {
                        "upload_id": "ticket",
                        "upload": {
                            "url": "https://storage.example/upload",
                            "headers": {"Content-Type": "application/octet-stream"},
                        },
                    }
                ), []
            assert args["if_match"] == etag and args["upload_id"] == "ticket"
            return json.dumps({"faces": 12}), []

    def put(url, *, content, headers, timeout):
        assert urlsplit(url).hostname == "storage.example"
        assert content.read() == body and headers == {"Content-Type": "application/octet-stream"}
        return httpx.Response(200)

    dest = tmp_path / "local.glb"
    brush = Brush()

    def transfer(request):
        assert "Authorization" not in request.headers
        return httpx.Response(200, content=body)

    with httpx.Client(transport=httpx.MockTransport(transfer)) as http:
        monkeypatch.setattr(brush_files.httpx, "stream", http.stream)
        result = json.loads(asyncio.run(brush_files.download_glb(brush, "room", str(dest))))
        assert dest.read_bytes() == body and result["etag"] == etag
        monkeypatch.setattr(brush_files.httpx, "put", put)
        asyncio.run(brush_files.upload_glb(brush, "room", str(dest), result["etag"]))
        assert calls[-2:] == ["brush/prepare_model_upload", "brush/commit_model_upload"]
        body = b"partial"
        with pytest.raises(ValueError, match="invalid GLB"):
            asyncio.run(brush_files.download_glb(brush, "room", str(dest)))
        assert dest.read_bytes() == src.read_bytes()


def test_token_store_clear_corrupt_recovery_and_setup_logout(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("BRUSH_MCP_URL", raising=False)
    store = brush_auth.BrushTokenStore(mcp_client.BRUSH_MCP_URL)
    store.directory.mkdir(parents=True, exist_ok=True)
    (store.directory / "tokens.json").write_text("{broken json", encoding="utf-8")
    (store.directory / "client.json").write_text("{broken json", encoding="utf-8")
    (store.directory / "discovery.json").write_text("{broken json", encoding="utf-8")

    assert asyncio.run(store.get_tokens()) is None
    assert asyncio.run(store.get_client_info()) is None
    with brush_auth.brush_oauth(mcp_client.BRUSH_MCP_URL) as auth:
        assert auth.context.oauth_metadata is None

    assert main(["setup", "--logout"]) == 0
    assert "Cleared saved Brush login." in capsys.readouterr().out
    assert store.clear() is False
    assert main(["setup", "--logout"]) == 0
    assert "No saved Brush login found." in capsys.readouterr().out


def test_loopback_url_bypasses_env_proxy(monkeypatch):
    assert mcp_client._is_loopback_url("http://127.0.0.1:8000/mcp")
    assert mcp_client._is_loopback_url("http://localhost:8000/mcp")
    assert not mcp_client._is_loopback_url(mcp_client.BRUSH_MCP_URL)

    captured = []
    real_async_client = mcp_client.httpx.AsyncClient

    def spy_client(**kwargs):
        captured.append(kwargs.get("trust_env"))
        return real_async_client(**kwargs)

    class EmptyResult:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    async def run():
        from contextlib import AsyncExitStack, asynccontextmanager

        monkeypatch.setattr(mcp_client.httpx, "AsyncClient", spy_client)

        @asynccontextmanager
        async def fake_http_client(url, http_client):
            yield object(), object(), lambda: None

        class FakeSession:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def initialize(self):
                return EmptyResult(instructions=None, capabilities=EmptyResult(tools=None))

        monkeypatch.setattr(mcp_client, "streamable_http_client", fake_http_client)
        monkeypatch.setattr(mcp_client, "ClientSession", FakeSession)

        tools = mcp_client.McpTools()
        async with AsyncExitStack() as stack:
            await tools.connect(stack, "local", {"url": "http://127.0.0.1:9000/mcp"})
            await tools.connect(stack, "remote", {"url": "https://brush.example/mcp"})
        assert tools.servers == {"local": 0, "remote": 0}

    asyncio.run(run())
    assert captured == [False, True]


def test_download_folder_file_streams_bytes_without_auth(tmp_path, monkeypatch):
    payload = b"\xff\xd8\xff\xe0synthetic-jpeg-bytes"

    class Brush:
        async def call(self, name, args, *, vision):
            assert name == "brush/get_folder_file_download_url"
            assert args == {"folder_id": 4, "file_id": "abc123"}
            return json.dumps(
                {
                    "id": "abc123",
                    "name": "venue.jpg",
                    "content_type": "image/jpeg",
                    "url": "https://storage.example/venue.jpg",
                }
            ), []

    def transfer(request):
        assert "Authorization" not in request.headers
        return httpx.Response(200, content=payload)

    dest = tmp_path / "venue.jpg"
    with httpx.Client(transport=httpx.MockTransport(transfer)) as http:
        monkeypatch.setattr(brush_files.httpx, "stream", http.stream)
        res = json.loads(asyncio.run(brush_files.download_folder_file(Brush(), 4, "abc123", str(dest))))
    assert dest.read_bytes() == payload
    assert res["bytes"] == len(payload) and res["name"] == "venue.jpg"
