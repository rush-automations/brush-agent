"""MCP tool discovery and dispatch for a terminal session."""

from __future__ import annotations

import json
import os
import re
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

BRUSH_MCP_URL = "https://brush-reality-capture.com/mcp"


def _is_loopback_url(url: str) -> bool:
    return (urlsplit(url).hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


def brush_server() -> dict[str, Any]:
    url = os.environ.get("BRUSH_MCP_URL") or BRUSH_MCP_URL
    if os.environ.get("BRUSH_API_KEY"):
        return {"url": url, "headers": {"Authorization": "Bearer ${BRUSH_API_KEY}"}}
    return {"url": url, "auth": "oauth"}


def load_servers(path: Path | None, *, brush: bool | None) -> dict[str, Any]:
    default_path = Path.home() / ".brush-agent" / "mcp.json"
    servers = {}
    if path is not None or default_path.is_file():
        config = json.loads((path or default_path).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict) or not isinstance(config.get("mcpServers"), dict):
            raise ValueError("MCP config must contain an mcpServers object")
        servers = config["mcpServers"]
    elif brush is None:
        brush = True
    if brush and "brush" not in servers:
        servers["brush"] = brush_server()
    if brush is False:
        servers.pop("brush", None)
    return servers


def _expand_values(values: dict[str, str]) -> dict[str, str]:
    if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
        raise ValueError("MCP headers and env must map names to strings")

    def lookup(match: re.Match) -> str:
        name = match[1]
        if not os.environ.get(name):
            raise ValueError(f"Missing environment variable {name}")
        return os.environ[name]

    return {k: re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lookup, v) for k, v in values.items()}


class McpTools:
    def __init__(self) -> None:
        self.tools: dict[str, tuple[ClientSession, types.Tool]] = {}
        self.servers: dict[str, int] = {}
        self.instructions: list[str] = []

    async def connect(self, stack: AsyncExitStack, name: str, config: dict[str, Any]) -> None:
        if not isinstance(config, dict) or ("url" in config) == ("command" in config):
            raise ValueError("Specify one MCP url or command")
        if not name or "/" in name:
            raise ValueError("Server names must be nonempty and cannot contain '/'")
        if "url" in config:
            if config.get("type", "http") not in ("http", "streamable-http"):
                raise ValueError("URL servers require Streamable HTTP")
            url = config["url"]
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                raise ValueError("Expected an HTTP(S) MCP URL")
            auth = None
            if config.get("auth") == "oauth":
                from .brush_auth import brush_oauth

                auth = stack.enter_context(brush_oauth(url))
            http = await stack.enter_async_context(
                httpx.AsyncClient(
                    auth=auth,
                    headers=_expand_values(config.get("headers", {})),
                    timeout=httpx.Timeout(30, read=300),
                    trust_env=not _is_loopback_url(url),
                )
            )
            reader, writer, _ = await stack.enter_async_context(streamable_http_client(url, http_client=http))
        else:
            if config.get("type", "stdio") != "stdio":
                raise ValueError("Command servers require stdio")
            args = config.get("args", [])
            if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                raise ValueError("MCP args must be a list of strings")
            params = StdioServerParameters(
                command=config["command"],
                args=args,
                cwd=config.get("cwd"),
                env=_expand_values(config.get("env", {})),
            )
            reader, writer = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(
            ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=330))
        )
        hello = await session.initialize()
        if hello.instructions:
            self.instructions.append(f"{name}: {hello.instructions}")
        self.servers[name] = 0
        if hello.capabilities.tools is None:
            return
        page = await session.list_tools()
        while True:
            for tool in page.tools:
                self.tools[f"{name}/{tool.name}"] = (session, tool)
                self.servers[name] += 1
            if not page.nextCursor:
                break
            page = await session.list_tools(params=types.PaginatedRequestParams(cursor=page.nextCursor))

    def _resolve(self, name: str) -> tuple[ClientSession, types.Tool]:
        if name in self.tools:
            return self.tools[name]
        if "/" not in name:
            matches = [key for key in self.tools if key.endswith(f"/{name}")]
            if len(matches) == 1:
                return self.tools[matches[0]]
            if len(matches) > 1:
                raise KeyError(f"Ambiguous MCP tool {name!r}; specify one of: {', '.join(matches)}")
        raise KeyError(f"Unknown MCP tool {name!r}")

    def describe(self, name: str) -> str:
        _, tool = self._resolve(name)
        return json.dumps(
            {"description": tool.description, "parameters": tool.inputSchema}, ensure_ascii=False
        )

    async def call(self, name: str, arguments: dict | None = None, *, vision: bool) -> tuple[str, list[dict]]:
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ValueError("MCP tool arguments must be a JSON object")
        session, tool = self._resolve(name)
        result = await session.call_tool(tool.name, arguments)
        text = []
        images = []
        for block in result.content:
            if isinstance(block, types.TextContent):
                text.append(block.text)
            elif isinstance(block, types.ImageContent) and vision:
                images.append(
                    {"type": "image_url", "image_url": {"url": f"data:{block.mimeType};base64,{block.data}"}}
                )
            elif isinstance(block, types.ResourceLink):
                text.append(f"{block.name}: {block.uri}")
            elif isinstance(block, types.EmbeddedResource) and isinstance(
                block.resource, types.TextResourceContents
            ):
                text.append(block.resource.text)
            else:
                text.append(f"[{block.type} content omitted]")
        if result.structuredContent and not text:
            text.append(json.dumps(result.structuredContent, ensure_ascii=False))
        if images:
            text.append(f"{len(images)} image(s) attached.")
        return ("Tool error: " if result.isError else "") + "\n".join(text), images
