"""Transfer local GLBs using the hosted Brush MCP server's signed URLs."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import httpx

from .glb import is_valid_glb
from .mcp_client import McpTools


async def _brush_json(mcp: McpTools, tool: str, **args) -> dict:
    result, _ = await mcp.call(f"brush/{tool}", args, vision=False)
    if result.startswith("Tool error:"):
        raise ValueError(result)
    return json.loads(result)


def _check_transfer(response: httpx.Response) -> None:
    if not response.is_success:
        # Signed URLs contain credentials. Report the status without the URL.
        raise ValueError(f"Brush file transfer failed (HTTP {response.status_code})")


def _download(url: str, dest: Path, *, validate_glb: bool = True) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "download.tmp"
        with httpx.stream("GET", url, timeout=120, follow_redirects=True) as response:
            _check_transfer(response)
            with staged.open("wb") as output:
                for chunk in response.iter_bytes():
                    output.write(chunk)
        if validate_glb and not is_valid_glb(staged):
            raise ValueError("Brush returned an invalid GLB")
        staged.replace(dest)


async def download_glb(mcp: McpTools, scan_id: str, output_glb: str) -> str:
    meta = await _brush_json(mcp, "get_model_download_url", scan_id=scan_id, format="glb", flatten=False)
    dest = Path(output_glb).resolve()
    await asyncio.to_thread(_download, meta["url"], dest, validate_glb=True)
    return json.dumps({"path": str(dest), "etag": meta["etag"], "bytes": dest.stat().st_size})


async def download_folder_file(mcp: McpTools, folder_id: int, file_id: str, output_path: str) -> str:
    meta = await _brush_json(mcp, "get_folder_file_download_url", folder_id=int(folder_id), file_id=file_id)
    dest = Path(output_path).resolve()
    await asyncio.to_thread(_download, meta["url"], dest, validate_glb=False)
    return json.dumps(
        {
            "path": str(dest),
            "name": meta.get("name"),
            "content_type": meta.get("content_type"),
            "bytes": dest.stat().st_size,
        }
    )


def _upload(ticket: dict, src: Path) -> None:
    with src.open("rb") as data:
        response = httpx.put(ticket["url"], headers=ticket["headers"], content=data, timeout=120)
    _check_transfer(response)


async def upload_glb(mcp: McpTools, scan_id: str, input_glb: str, if_match: str) -> str:
    if not if_match or not if_match.strip():
        raise ValueError("Use the ETag from the download or get_model_state for a new scan")
    src = Path(input_glb)
    if not is_valid_glb(src):
        raise ValueError(f"Expected a valid GLB at {src}")
    ticket = await _brush_json(mcp, "prepare_model_upload", scan_id=scan_id)
    await asyncio.to_thread(_upload, ticket["upload"], src)
    result = await _brush_json(
        mcp,
        "commit_model_upload",
        scan_id=scan_id,
        upload_id=ticket["upload_id"],
        format="glb",
        encoding="identity",
        if_match=if_match,
    )
    return json.dumps(result)
