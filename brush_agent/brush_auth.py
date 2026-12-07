"""Browser sign-in for the hosted Brush MCP server using the SDK's PKCE flow."""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import sys
import tempfile
import time
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
)


class BrushTokenStore:
    def __init__(self, url: str):
        server_id = hashlib.sha256(url.encode()).hexdigest()
        self.directory = Path.home() / ".brush-agent" / "oauth" / server_id

    def save(self, name: str, model: OAuthClientInformationFull | OAuthToken | OAuthMetadata) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(model.model_dump_json())
            os.replace(tmp, self.directory / name)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def clear(self) -> bool:
        removed = False
        for name in ("tokens.json", "client.json", "discovery.json"):
            path = self.directory / name
            if path.is_file():
                removed = True
            path.unlink(missing_ok=True)
        return removed

    async def get_tokens(self) -> OAuthToken | None:
        path = self.directory / "tokens.json"
        if not path.is_file():
            return None
        try:
            return OAuthToken.model_validate_json(path.read_bytes())
        except (ValueError, OSError):
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.save("tokens.json", tokens)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        path = self.directory / "client.json"
        if not path.is_file():
            return None
        try:
            return OAuthClientInformationFull.model_validate_json(path.read_bytes())
        except (ValueError, OSError):
            return None

    async def set_client_info(self, info: OAuthClientInformationFull) -> None:
        self.save("client.json", info)


@contextmanager
def brush_oauth(url: str):
    expected_state = ""
    result = None

    class Callback(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self):
            nonlocal result
            parts = urlsplit(self.path)
            params = parse_qs(parts.query)
            state = params.get("state", [""])[0]
            if parts.path != "/callback" or not state or not secrets.compare_digest(state, expected_state):
                self.send_error(400)
                return
            code = params.get("code", [""])[0]
            result = code, state
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(
                b"Return to brush-agent in your terminal." if code else b"Brush access was declined."
            )

        def log_message(self, format, *args):
            pass  # The callback URL contains the authorization code.

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        server.timeout = 1
        uri = f"http://127.0.0.1:{server.server_port}/callback"

        async def open_browser(auth_url: str) -> None:
            nonlocal expected_state, result
            expected_state = parse_qs(urlsplit(auth_url).query)["state"][0]
            result = None
            print("Sign in to Brush in your browser to connect this terminal.", file=sys.stderr, flush=True)
            if not await asyncio.to_thread(webbrowser.open, auth_url):
                print(auth_url, file=sys.stderr, flush=True)

        async def callback() -> tuple[str, str]:
            deadline = time.monotonic() + 300
            while result is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Brush browser sign-in timed out")
                await asyncio.to_thread(server.handle_request)
            if not result[0]:
                raise ValueError("Brush access was declined")
            return result

        store = BrushTokenStore(url)
        provider = OAuthClientProvider(
            server_url=url,
            storage=store,
            client_metadata=OAuthClientMetadata(
                client_name="brush-agent CLI",
                redirect_uris=[uri],
                token_endpoint_auth_method="none",
                scope="mcp:read mcp:write",
            ),
            redirect_handler=open_browser,
            callback_handler=callback,
        )
        # The SDK keeps discovery and expiration in memory. Restore them so the next
        # CLI invocation refreshes at Brush's advertised /oauth/token endpoint.
        metadata = store.directory / "discovery.json"
        tokens = store.directory / "tokens.json"
        if metadata.is_file() and tokens.is_file():
            try:
                provider.context.oauth_metadata = OAuthMetadata.model_validate_json(metadata.read_bytes())
                lifetime = OAuthToken.model_validate_json(tokens.read_bytes()).expires_in
                if lifetime is not None:
                    provider.context.token_expiry_time = tokens.stat().st_mtime + lifetime
            except (ValueError, OSError):
                pass
        try:
            yield provider
        finally:
            if provider.context.oauth_metadata:
                store.save("discovery.json", provider.context.oauth_metadata)
