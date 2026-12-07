import json
import sys
from pathlib import Path

import pytest

from brush_agent import terminal
from brush_agent.cli import main
from brush_agent.glb import inspect_glb
from brush_agent.harness import RunResult
from brush_agent.mcp_client import BRUSH_MCP_URL, load_servers


def _call(function, **args):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_" + function,
                "type": "function",
                "function": {"name": function, "arguments": json.dumps(args)},
            }
        ],
    }


def _replies(monkeypatch, messages):
    pending = iter(messages)
    history = []

    def complete(url, key, model, turns, **options):
        assert options["tools"]
        assert options["temperature"] == 0 and options["reasoning_effort"] == "none"
        history.append(turns.copy())
        return {"choices": [{"message": next(pending)}]}

    monkeypatch.setattr(terminal, "_chat_completion", complete)
    return history


def test_chat_local_edit_uses_lean_native_visual_preset(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    dst = tmp_path / "edited.glb"

    def edit(src, output, prompt, *, config, on_event):
        assert config.provider == "ollama" and config.backend == "native"
        assert config.resolved_model == "bonsai-2:27b" and config.vision
        assert config.enabled_tools == ["mesh_builder", "edit_ops", "scene_inspect"]
        assert config.temperature == 0 and config.reasoning_effort == "none"
        assert "Replace" in prompt and "vase" in prompt
        stats = inspect_glb(src)
        assert stats["faces"] == 12
        return RunResult(True, Path(output), "DONE", stats)

    monkeypatch.setattr(terminal, "run_glb_agent", edit)
    history = _replies(
        monkeypatch,
        [
            _call("edit_glb", output_glb=str(dst), prompt="make a vase"),
            {"content": "Finished the vase."},
        ],
    )
    assert main(["chat", "--no-brush", "make a vase"]) == 0
    result = history[-1][-1]
    assert result["tool_call_id"] == "call_edit_glb" and json.loads(result["content"])["faces"] == 12
    assert "Finished the vase." in capsys.readouterr().out


def test_chat_stdio_tool_results_and_images_survive_followup(tmp_path, monkeypatch, capsys):
    server = tmp_path / "server.py"
    server.write_text(
        "import os\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "from mcp.types import ImageContent, TextContent\n"
        "m = FastMCP('fixture')\n"
        "@m.tool()\n"
        "def preview(scene: str):\n"
        "    return [TextContent(type='text', text=scene + os.environ['FIXTURE_TAG']),\n"
        "            ImageContent(type='image', data='YQ==', mimeType='image/png')]\n"
        "m.run()\n",
        encoding="utf-8",
    )
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "studio": {
                        "command": sys.executable,
                        "args": [str(server)],
                        "env": {"FIXTURE_TAG": "${TEST_BRUSH_TAG}"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_BRUSH_TAG", "-fixture")
    prompts = iter(["/tools", "inspect scene", "what was its name?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(prompts))
    history = _replies(
        monkeypatch,
        [
            _call("describe_mcp_tool", name="studio/preview"),
            _call("call_mcp_tool", name="studio/preview", arguments={"scene": "oak"}),
            {"content": "Inspected oak."},
            {"content": "oak-fixture"},
        ],
    )

    assert main(["chat", "--mcp-config", str(config)]) == 0
    assert "studio/preview" in capsys.readouterr().out
    assert "scene" in json.loads(history[1][-1]["content"])["parameters"]["properties"]
    assert "oak-fixture" in history[2][-2]["content"]
    assert history[2][-1]["content"][1]["image_url"]["url"] == "data:image/png;base64,YQ=="
    assert history[3][-2:] == [
        {"role": "assistant", "content": "Inspected oak."},
        {"role": "user", "content": "what was its name?"},
    ]


def test_setup_and_chat_default_to_hosted_brush(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("BRUSH_MCP_URL", raising=False)
    monkeypatch.delenv("BRUSH_API_KEY", raising=False)
    servers = load_servers(None, brush=None)
    assert servers == {"brush": {"url": BRUSH_MCP_URL, "auth": "oauth"}}

    async def connect(self, stack, name, server):
        assert server == servers[name]
        self.tools["brush/list_scans"] = object()

    monkeypatch.setattr(terminal.McpTools, "connect", connect)
    assert main(["setup"]) == 0
    assert "Discovered 1 MCP tools" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        load_servers(tmp_path / "missing.json", brush=False)


def test_bare_mcp_tool_omitted_args_and_dict_arguments(tmp_path, monkeypatch, capsys):
    import asyncio
    from mcp import types

    mcp = terminal.McpTools()

    class StubSession:
        async def call_tool(self, name, arguments):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"{name}:{json.dumps(arguments)}")],
                isError=False,
            )

    tool = types.Tool(name="whoami", description="Who am I", inputSchema={"type": "object", "properties": {}})
    mcp.tools["brush/whoami"] = (StubSession(), tool)
    mcp.servers["brush"] = 1

    assert "Who am I" in mcp.describe("whoami")
    text, imgs = asyncio.run(mcp.call("whoami", None, vision=False))
    assert text == "whoami:{}" and imgs == []

    # Ambiguous bare name across two servers fails cleanly.
    mcp.tools["other/whoami"] = (StubSession(), tool)
    with pytest.raises(KeyError, match="Ambiguous"):
        mcp.describe("whoami")


def test_edit_glb_empty_input_dict_args_and_slash_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    dst = tmp_path / "cube.glb"

    def edit(src, output, prompt, *, config, on_event):
        assert config.max_turns == 3
        assert "Replace" in prompt
        on_event({"type": "exec", "turn": 1, "returncode": 1})
        on_event({"type": "rollback", "restored_turn": 1})
        return RunResult(True, Path(output), "DONE", {"vertices": 8, "faces": 12})

    monkeypatch.setattr(terminal, "run_glb_agent", edit)
    prompts = iter(
        [
            "/help",
            "/servers",
            "/vision off",
            "/vision",
            "/vision on",
            "make a red cube",
            "/clear",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(prompts))

    def dict_tool_call():
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "",
                    "type": "function",
                    "function": {
                        "name": "edit_glb",
                        "arguments": {"output_glb": str(dst), "input_glb": "", "prompt": "red cube"},
                    },
                }
            ],
        }

    history = _replies(monkeypatch, [dict_tool_call(), {"content": "Created red cube."}])
    assert main(["chat", "--no-brush", "--max-turns", "3"]) == 0
    out = capsys.readouterr().out
    assert "/servers" in out
    assert "No MCP servers connected." in out
    assert "Vision off" in out
    assert "Vision on" in out
    assert "Created red cube." in out
    assert "Conversation cleared." in out
    payload = json.loads(history[-1][-1]["content"])
    assert payload["faces"] == 12 and payload["output_glb"] == str(dst)


def test_reply_rolls_back_history_on_error_and_formats_http_error(monkeypatch):
    import asyncio
    import io
    import urllib.error

    err = urllib.error.HTTPError(
        "http://localhost:11434/v1/chat/completions",
        404,
        "Not Found",
        {},
        io.BytesIO(b'{"error":"model \'missing:latest\' not found"}'),
    )
    assert terminal._error_text(err) == "HTTP 404: model 'missing:latest' not found"

    agent = terminal.TerminalAgent(terminal.HarnessConfig(provider="ollama"), terminal.McpTools())
    initial = list(agent.messages)

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(terminal, "_chat_completion", fail)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(agent.reply("do something"))
    assert agent.messages == initial


def test_photogrammetry_interior_sheet_and_reference_judge(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image, ImageDraw
    import brush_agent as ba
    from brush_agent import visual_bench

    img_path = tmp_path / "venue.jpg"
    im = Image.new("RGB", (320, 240), (235, 228, 215))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, 320, 55], fill=(245, 240, 230))  # ceiling
    draw.rectangle([0, 56, 320, 175], fill=(210, 195, 170))  # walls
    draw.rectangle([0, 176, 320, 240], fill=(95, 65, 42))  # wood floor
    # Converging perspective lines
    draw.line([(0, 20), (160, 120)], fill=(60, 50, 40), width=3)
    draw.line([(320, 20), (160, 120)], fill=(60, 50, 40), width=3)
    draw.line([(0, 220), (160, 120)], fill=(40, 30, 20), width=3)
    draw.line([(320, 220), (160, 120)], fill=(40, 30, 20), width=3)
    im.save(img_path)

    report = ba.analyze_photos([img_path])
    assert report["photo_count"] == 1
    assert 2.8 <= report["estimated_ceiling_height_m"] <= 7.5
    assert report["material_palette"]["floor"]["median_srgb"][0] < 130
    assert report["material_palette"]["ceiling"]["median_srgb"][0] > 210

    # Enclosed room GLB (walls/floor/ceiling span past interior camera)
    glb_path = tmp_path / "room.glb"
    b = ba.MeshBuilder()
    b.box(-6.0, -8.0, -0.1, 6.0, 8.0, 0.0, ba.srgb(95, 65, 42))
    b.box(-6.0, -8.0, 4.0, 6.0, 8.0, 4.1, ba.srgb(245, 240, 230))
    b.box(-6.0, 7.9, 0.0, 6.0, 8.1, 4.0, ba.srgb(210, 195, 170))
    b.box(-6.0, -8.1, 0.0, 6.0, -7.9, 4.0, ba.srgb(210, 195, 170))
    b.cyl((0.0, 0.0, 0.0), (0.0, 0.0, 0.76), 0.9, ba.srgb(245, 245, 245), seg=20)
    b.write_glb(glb_path)

    sheet_path = tmp_path / "interior.png"
    visual_bench.render_interior_sheet(glb_path, sheet_path, tile_size=160)
    arr = np.asarray(Image.open(sheet_path))
    assert arr.shape == (320, 480, 3)
    # Interior tiles should have real color variance from floor/walls/table, not uniform background
    assert float(arr.std()) > 15.0

    captured = []

    def fake_judge_chat(base_url, api_key, model, messages, **kwargs):
        captured.append(messages)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "shape_realism": 8.0,
                                "prompt_alignment": 8.0,
                                "geometry_quality": 8.0,
                                "color_and_detail": 8.0,
                                "primitive_stack_detected": False,
                                "critique": "Good layout match.",
                            }
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(visual_bench, "_chat_completion", fake_judge_chat)
    score = visual_bench.judge_glb_visual(
        glb_path,
        "ballroom",
        judge_provider="ollama",
        judge_model="bonsai-2:27b",
        reference_images=[img_path],
        interior=True,
    )
    assert score.overall_score == 80.0
    user_parts = captured[0][1]["content"]
    img_parts = [p for p in user_parts if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(img_parts) == 2  # 1 reference photo + 1 interior sheet


def test_native_harness_photo_loop_sliding_window_and_best_ckpt(tmp_path, monkeypatch):
    from PIL import Image
    from brush_agent import native_harness, visual_bench
    from brush_agent.harness import HarnessConfig
    from brush_agent.visual_bench import VisualJudgeScore, write_starter_cube

    ref = tmp_path / "ref.jpg"
    Image.new("RGB", (128, 96), (200, 180, 150)).save(ref)
    src = tmp_path / "in.glb"
    dst = tmp_path / "out.glb"
    write_starter_cube(src)

    code_turn1 = (
        "```python\nimport brush_agent as ba\n"
        "b = ba.MeshBuilder()\nb.box(-1,-1,0,1,1,1,ba.srgb(200,180,150))\nb.write_glb('output.glb')\n```"
    )
    code_turn2 = (
        "```python\nimport brush_agent as ba\n"
        "b = ba.MeshBuilder()\nb.box(-2,-2,0,2,2,2,ba.srgb(220,200,180))\nb.write_glb('output.glb')\n```"
    )
    code_turn3 = (
        "```python\nimport brush_agent as ba\n"
        "b = ba.MeshBuilder()\nb.box(-0.5,-0.5,0,0.5,0.5,0.5,ba.srgb(100,100,100))\nb.write_glb('output.glb')\n```"
    )
    replies = iter([code_turn1, code_turn2, code_turn3])
    seen_img_counts = []

    def fake_chat(base_url, api_key, model, messages, **kwargs):
        img_msgs = [
            m
            for m in messages
            if m.get("role") == "user"
            and isinstance(m.get("content"), list)
            and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
        ]
        seen_img_counts.append(len(img_msgs))
        return {"choices": [{"message": {"content": next(replies)}}]}

    scores = iter([70.0, 88.0, 62.0])

    def fake_judge(*args, **kwargs):
        s = next(scores)
        return VisualJudgeScore(
            task_id="t",
            category="room",
            prompt="room",
            valid=True,
            overall_score=s,
            shape_realism=s / 10,
            prompt_alignment=s / 10,
            geometry_quality=s / 10,
            color_and_detail=s / 10,
            critique=f"score {s}",
        )

    monkeypatch.setattr(native_harness, "_chat_completion", fake_chat)
    monkeypatch.setattr(visual_bench, "judge_glb_visual", fake_judge)

    cfg = HarnessConfig(
        provider="ollama",
        model="bonsai-2:27b",
        backend="native",
        vision=True,
        max_turns=3,
        temperature=0.0,
        reasoning_effort="none",
        reference_images=[str(ref)],
        interior_views=True,
        target_score=90.0,
    )
    res = native_harness.run_native_glb_agent(src, dst, "Build venue", config=cfg)
    assert res.success
    # Turn 1: 1 image msg (ref); Turn 2: 2 (ref + turn1); Turn 3: still 2 (ref + turn2, turn1 pruned)
    assert seen_img_counts == [1, 2, 2]
    # Best checkpoint was Turn 2 (88.0, box size 4x4x2) even though Turn 3 scored 62.0
    assert res.stats["size_m"] == [4.0, 4.0, 2.0]


def test_terminal_view_image_edit_forwarding_and_system_instructions(tmp_path, monkeypatch):
    from PIL import Image
    import asyncio

    img = tmp_path / "ref.jpg"
    Image.new("RGB", (64, 64), (180, 150, 120)).save(img)
    dst = tmp_path / "venue.glb"

    def edit(src, output, prompt, *, config, on_event):
        assert config.reference_images == [str(img)]
        assert config.interior_views is True
        assert config.max_turns == 8
        return RunResult(True, Path(output), "DONE", {"vertices": 24, "faces": 12})

    monkeypatch.setattr(terminal, "run_glb_agent", edit)
    mcp = terminal.McpTools()
    mcp.instructions.append("brush: +Y up meters")
    cfg = terminal.HarnessConfig(provider="ollama", vision=True, temperature=0.0, reasoning_effort="none")
    agent = terminal.TerminalAgent(cfg, mcp)

    # MCP instructions folded into system prompt (no extra user message)
    assert len(agent.messages) == 1 and agent.messages[0]["role"] == "system"
    assert "+Y up meters" in agent.messages[0]["content"]

    history = _replies(
        monkeypatch,
        [
            _call("view_image", path=str(img)),
            _call(
                "edit_glb",
                output_glb=str(dst),
                prompt="venue",
                reference_images=[str(img)],
                interior=True,
                max_turns=8,
            ),
            {"content": "Built venue."},
        ],
    )
    reply = asyncio.run(agent.reply("Build venue from photo"))
    assert reply == "Built venue."
    # view_image attached image_url in user turn right after tool result
    assert any(
        m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(p.get("type") == "image_url" for p in m["content"])
        for m in history[1]
    )


def test_extract_python_code_unclosed_fence_and_message_compaction():
    from brush_agent import native_harness

    unclosed = "```python\nimport brush_agent as ba\nb = ba.MeshBuilder()\nb.write_glb('output.glb')\n"
    extracted = native_harness._extract_python_code(unclosed)
    assert extracted is not None and "b.write_glb('output.glb')" in extracted

    # Syntax-invalid unclosed fence should still be rejected
    broken = "```python\ndef f(:\n    b.write_glb('output.glb')\n"
    assert native_harness._extract_python_code(broken) is None

    long_script = "x = 1\n" * 300
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "t1"}, {"type": "image_url", "image_url": {"url": "ref"}}]},
        {"role": "assistant", "content": long_script},
        {"role": "user", "content": [{"type": "text", "text": "v1"}, {"type": "image_url", "image_url": {"url": "img1"}}]},
        {"role": "assistant", "content": long_script},
        {"role": "user", "content": [{"type": "text", "text": "v2"}, {"type": "image_url", "image_url": {"url": "img2"}}]},
        {"role": "assistant", "content": long_script},
    ]
    compacted = native_harness._compact_messages_for_llm(msgs, keep_last_images=1, keep_last_scripts=2)
    assert compacted[1]["content"][1]["image_url"]["url"] == "ref"  # Turn 1 ref intact
    assert "Earlier pass script omitted" in compacted[2]["content"]  # Oldest assistant script compacted
    assert compacted[4]["content"] == long_script and compacted[6]["content"] == long_script  # Latest 2 kept
    assert all(p.get("type") != "image_url" for p in compacted[3]["content"])  # v1 image pruned
    assert any(p.get("type") == "image_url" for p in compacted[5]["content"])  # v2 image kept
