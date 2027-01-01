"""Small, project-owned Nemotron agent with Groq provider failover."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
MAX_FILE_BYTES = 300_000
PROVIDER_ATTEMPTS = 5
EMPTY_RESPONSE_ATTEMPTS = 3
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
DEFAULT_PROVIDER_READ_TIMEOUT_SECONDS = 90
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
LAST_AGENT_ERROR: str | None = None


def load_local_env() -> None:
    """Read a simple KEY=VALUE .env file without overwriting process settings."""
    if not ENV_FILE.is_file():
        return
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key.replace("_", "").isalnum():
            os.environ.setdefault(key, value)


def _provider_error_detail(exc: requests.RequestException, limit: int = 700) -> str:
    """Include the provider's safe error message, which requests.HTTPError omits."""
    response = getattr(exc, "response", None)
    if response is None:
        return ""
    try:
        payload = response.json()
    except (ValueError, requests.RequestException):
        payload = None
    if isinstance(payload, dict):
        detail = payload.get("error", payload)
        if isinstance(detail, dict):
            parts = [detail.get(key) for key in ("code", "type", "message") if detail.get(key)]
            text = "; ".join(str(part) for part in parts)
        else:
            text = str(detail)
    else:
        text = str(getattr(response, "text", "") or "")
    text = " ".join(text.split())
    return text[:limit]


def _normalize_messages_for_provider(messages, provider_name):
    """Remove model-specific reasoning fields before replaying to Groq."""
    if str(provider_name).casefold() != "groq":
        return messages
    normalized = []
    for item in messages:
        if isinstance(item, dict) and item.get("role") == "assistant":
            item = dict(item)
            item.pop("reasoning_content", None)
            item.pop("reasoning", None)
        normalized.append(item)
    return normalized


load_local_env()


def _safe_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    if resolved != ROOT and ROOT not in resolved.parents:
        raise ValueError("path must stay inside this project directory")
    return resolved


def _read_file(path: str) -> str:
    file_path = _safe_path(path)
    if any(part in {".private", ".git", "logs"} for part in file_path.parts) or file_path.name == ".env":
        raise ValueError("private credentials and runtime logs are not available to the agent")
    if not file_path.is_file():
        raise ValueError("read_file accepts existing regular files only")
    data = file_path.read_bytes()
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"file is larger than the {MAX_FILE_BYTES}-byte read limit")
    return data.decode("utf-8", errors="replace")


def _write_file(path: str, content: str) -> str:
    file_path = _safe_path(path)
    if any(part in {".private", ".git", "logs"} for part in file_path.parts) or file_path.name == ".env":
        raise ValueError("private credentials and runtime logs are protected")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {file_path}"


def _list_directory(path: str = ".") -> list[dict[str, object]]:
    directory = _safe_path(path)
    if not directory.is_dir():
        raise ValueError("path is not a directory")
    rows = []
    for child in sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.casefold()))[:250]:
        rows.append({"name": child.name, "type": "directory" if child.is_dir() else "file",
                     "size": child.stat().st_size if child.is_file() else None})
    return rows


def _run_command(argv: list[str]) -> dict[str, object]:
    if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
        raise ValueError("argv must be a non-empty list of strings; shell syntax is not supported")
    executable = Path(argv[0]).name
    if executable not in {"python", "python3"}:
        raise ValueError(f"command is not allowed: {executable}")
    if executable in {"python", "python3"}:
        if len(argv) < 2 or argv[1] in {"-c", "-m"}:
            raise ValueError("Python is allowed only to run a project script")
        script = _safe_path(argv[1])
        allowed_scripts = {
        }
        if script not in allowed_scripts:
            raise ValueError("Python commands are disabled for story-writing stages")
        argv = [sys.executable, str(script), *argv[2:]]
        timeout = 90
    for arg in argv[1:]:
        if arg.startswith("/"):
            try:
                _safe_path(arg)
            except ValueError:
                raise
    result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                            timeout=timeout, check=False, shell=False)
    return {"exit_code": result.returncode, "stdout": result.stdout[-12000:],
            "stderr": result.stderr[-4000:]}


TOOLS = [
    {"type": "function", "function": {"name": "list_directory", "description": "List files in a project directory before reading one.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a UTF-8 text file inside the project.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write UTF-8 text to a file inside the project.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a bounded project command. Supply argv as a list; shell syntax is unavailable.",
     "parameters": {"type": "object", "properties": {"argv": {"type": "array", "items": {"type": "string"}}}, "required": ["argv"]}}},
    {"type": "function", "function": {"name": "agnes_video_generator",
     "description": "Generate the complete exactly 12-second, vertical 9:16, 720P Agnes AI Roblox-inspired blocky 3D random story from the supplied prompt. Follow its three timed 4-second visual beats, perform the exact 42-word, three-line spoken script at 3.5 words per second with clear voice-synced delivery and no opening dead air, and include native sound effects/game ambience plus exactly one continuous original low-volume instrumental music bed. Match its steady approximately 105 BPM pulse to the narration at about two spoken words per beat, using a seven-beat phrase for each 14-word line; keep that tempo and bed uninterrupted from the first to last frame. Use no baked-in captions, on-screen text, logos, watermarks, or branded characters.",
     "parameters": {"type": "object", "properties": {
         "prompt": {"type": "string", "description": "The complete Agnes Roblox-style story-video prompt, including three timed visual beats, the exact three-line spoken script, blocky world/avatar actions, dynamic camera direction, exclusions, and native audio instructions."},
         "output_path": {"type": "string", "description": "Cycle-local agnes_source.mp4 path inside growth_workspace/cycles."}},
         "required": ["prompt", "output_path"]}}},
]


def _agnes_video_generator(prompt: str, output_path: str) -> dict[str, str]:
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("prompt must contain 1 to 4000 characters")
    video_path = _safe_path(output_path)
    cycles_root = (ROOT / "growth_workspace" / "cycles").resolve()
    if (cycles_root not in video_path.parents or video_path.name != "agnes_source.mp4"
            or video_path.suffix.lower() != ".mp4"):
        raise ValueError("output_path must be a cycle-local agnes_source.mp4 inside growth_workspace/cycles")
    video_path.parent.mkdir(parents=True, exist_ok=True)
    from production.agnes_video import generate_video

    result = generate_video(prompt.strip(), video_path)
    result_path = Path(result).resolve() if result else video_path.resolve()
    if result_path != video_path.resolve() or not result_path.is_file():
        raise RuntimeError("Agnes did not produce the requested video file")
    return {"status": "completed", "video_path": str(result_path)}


def _call_tool(name: str, args: dict) -> object:
    handlers = {"list_directory": _list_directory, "read_file": _read_file,
                "write_file": _write_file, "run_command": _run_command,
                "agnes_video_generator": _agnes_video_generator}
    if name not in handlers:
        raise ValueError(f"unknown tool: {name}")
    return handlers[name](**args)


def run_agent(prompt: str, required_tool: str | None = None,
              allowed_tools: set[str] | tuple[str, ...] | list[str] | None = None) -> str | None:
    """Run against Nemotron, failing over to Groq when its provider fails."""
    global LAST_AGENT_ERROR
    LAST_AGENT_ERROR = None
    load_local_env()
    try:
        response_timeout = int(os.environ.get(
            "AGENT_PROVIDER_READ_TIMEOUT_SECONDS",
            str(DEFAULT_PROVIDER_READ_TIMEOUT_SECONDS),
        ))
        if response_timeout <= 0:
            raise ValueError
    except ValueError:
        LAST_AGENT_ERROR = "AGENT_PROVIDER_READ_TIMEOUT_SECONDS must be a positive integer"
        print(f"AI_AGENT_ERROR={LAST_AGENT_ERROR}", file=sys.stderr)
        return None
    configured_groq_model = os.environ.get("GROQ_MODEL", "").strip()
    providers = [
        {
            "name": "NVIDIA",
            "key": os.environ.get("NVIDIA_API_KEY", "").strip(),
            "url": os.environ.get(
                "NVIDIA_API_URL", "https://integrate.api.nvidia.com/v1/chat/completions"
            ).strip(),
            "model": os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b").strip(),
        },
        {
            "name": "Groq",
            "key": os.environ.get("GROQ_API_KEY", "").strip(),
            "url": os.environ.get(
                "GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions"
            ).strip(),
            "model": configured_groq_model or DEFAULT_GROQ_MODEL,
        },
    ]
    active_provider = 0
    if not providers[0]["key"] and providers[1]["key"]:
        active_provider = 1
        print("AI_AGENT_FAILOVER=Groq; reason=missing NVIDIA_API_KEY", file=sys.stderr)
    if not providers[active_provider]["key"]:
        LAST_AGENT_ERROR = "missing NVIDIA_API_KEY and GROQ_API_KEY; configure at least one provider"
        print(f"AI_AGENT_ERROR={LAST_AGENT_ERROR}", file=sys.stderr)
        return None
    system = (
        "You are the lightweight production agent for this standalone Hermes YouTube project. "
        "Use only the supplied project tools; all file paths must stay inside the project directory. "
        "Use list_directory before reading uncertain paths. No shell syntax is available. "
        "All videos are original Agnes AI Roblox-inspired blocky 3D stories with three timed 4-second "
        "visual beats and exactly three supplied spoken lines totaling 42 words at 3.5 words per second; "
        "include one continuous original instrumental background music bed in the generated video audio. "
        "Match its steady approximately 105 BPM pulse to narration at about two spoken words per beat, "
        "with one seven-beat phrase per 14-word line; keep tempo and music uninterrupted throughout. "
        "Never use stock footage, external video, post-clip narration, or separate music files. "
        "Use original avatars, natural speech, and subtle game sounds. Keep the final video to 12 seconds. "
        "Follow the user's stage instructions exactly. Never claim an artifact was written unless "
        "write_file succeeded. Return a concise completion note and the requested marker."
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    empty_responses = 0
    all_tool_names = {item["function"]["name"] for item in TOOLS}
    if allowed_tools is None:
        available_tool_names = ({required_tool} if required_tool else
                                all_tool_names - {"agnes_video_generator"})
    else:
        available_tool_names = set(allowed_tools)
    if required_tool and required_tool not in available_tool_names:
        LAST_AGENT_ERROR = f"required tool is not allowed in this agent stage: {required_tool}"
        return None
    if available_tool_names - all_tool_names:
        LAST_AGENT_ERROR = "unknown allowed tool: " + ", ".join(sorted(available_tool_names - all_tool_names))
        return None
    available_tools = [item for item in TOOLS
                       if item["function"]["name"] in available_tool_names]
    required_tool_pending = required_tool
    if required_tool_pending and required_tool_pending not in available_tool_names:
        LAST_AGENT_ERROR = f"unknown required tool: {required_tool_pending}"
        return None
    while True:
        provider = providers[active_provider]
        body = {"model": provider["model"], "messages": messages, "tools": available_tools,
                "tool_choice": ({"type": "function", "function": {"name": required_tool_pending}}
                                if required_tool_pending else "auto"),
                "temperature": 0.2, "max_tokens": 8192}
        headers = {"Authorization": f"Bearer {provider['key']}", "Content-Type": "application/json"}
        try:
            for attempt in range(1, PROVIDER_ATTEMPTS + 1):
                try:
                    response = requests.post(
                        provider["url"], headers=headers, json=body,
                        timeout=(20, response_timeout),
                    )
                    response.raise_for_status()
                    break
                except requests.RequestException as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    retryable = (
                        isinstance(exc, (requests.ConnectionError, requests.Timeout))
                        or status in RETRYABLE_STATUS_CODES
                    )
                    if not retryable or attempt == PROVIDER_ATTEMPTS:
                        raise
                    delay = min(4, 2 ** (attempt - 1))
                    if isinstance(exc, requests.ReadTimeout):
                        print(
                            f"AI_AGENT_TIMEOUT=provider={provider['name']} model={provider['model']} "
                            f"read_timeout={response_timeout}s; retry={attempt}/{PROVIDER_ATTEMPTS - 1}",
                            file=sys.stderr,
                        )
                    print(
                        f"AI_AGENT_RETRY=provider={provider['name']} model={provider['model']} "
                        f"attempt={attempt}/{PROVIDER_ATTEMPTS} delay={delay}s "
                        f"error={type(exc).__name__} status={status or 'none'} "
                        f"detail={_provider_error_detail(exc) or 'no response body'}",
                        file=sys.stderr,
                    )
                    time.sleep(delay)
            choice = response.json()["choices"][0]
            message = choice["message"]
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            detail = _provider_error_detail(exc)
            error = (
                f"{type(exc).__name__}; status={status or 'none'}; "
                f"detail={detail or str(exc)[:400]}"
            )
            if active_provider == 0 and providers[1]["key"]:
                active_provider = 1
                messages = _normalize_messages_for_provider(messages, providers[active_provider]["name"])
                empty_responses = 0
                print(
                    f"AI_AGENT_FAILOVER=NVIDIA->Groq; primary_error={error}", file=sys.stderr
                )
                continue
            LAST_AGENT_ERROR = f"{provider['name']} provider failed: {error}"
            if active_provider == 0:
                LAST_AGENT_ERROR += "; GROQ_API_KEY is not configured, so no fallback was available"
            print(f"AI_AGENT_PROVIDER_ERROR={LAST_AGENT_ERROR}", file=sys.stderr)
            return None
        calls = message.get("tool_calls") or []
        if not calls:
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            empty_responses += 1
            if empty_responses < EMPTY_RESPONSE_ATTEMPTS:
                delay = min(4, 2 ** (empty_responses - 1))
                print(
                    f"AI_AGENT_RETRY=model returned no text or tool calls "
                    f"attempt={empty_responses}/{EMPTY_RESPONSE_ATTEMPTS} delay={delay}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
                messages.append({
                    "role": "user",
                    "content": "Continue the requested task now. Do not return an empty response. Use the supplied tools when needed, write the required file exactly as instructed, and finish with a concise completion note and the requested marker.",
                })
                continue
            finish_reason = choice.get("finish_reason")
            LAST_AGENT_ERROR = (
                "model returned no text or tool calls"
                + (f" (finish_reason={finish_reason})" if finish_reason else "")
            )
            if active_provider == 0 and providers[1]["key"]:
                active_provider = 1
                messages = _normalize_messages_for_provider(messages, providers[active_provider]["name"])
                empty_responses = 0
                print("AI_AGENT_FAILOVER=NVIDIA->Groq; primary returned empty responses", file=sys.stderr)
                continue
            LAST_AGENT_ERROR = f"{provider['name']} {LAST_AGENT_ERROR}"
            if active_provider == 0:
                LAST_AGENT_ERROR += "; GROQ_API_KEY is not configured, so no fallback was available"
            print(f"AI_AGENT_ERROR={LAST_AGENT_ERROR}", file=sys.stderr)
            return None
        messages.append(message)
        for call in calls:
            function = call.get("function", {})
            try:
                if function.get("name") not in available_tool_names:
                    raise ValueError(f"tool is not allowed in this agent stage: {function.get('name', '')}")
                if required_tool_pending and function.get("name") != required_tool_pending:
                    raise ValueError(f"required tool call was {required_tool_pending}")
                args = json.loads(function.get("arguments") or "{}")
                result = _call_tool(function.get("name", ""), args)
                result_text = json.dumps(result, ensure_ascii=False, default=str)
                if required_tool_pending:
                    required_tool_pending = None
                    return result_text
            except Exception as exc:
                if required_tool_pending:
                    LAST_AGENT_ERROR = (
                        f"required tool {required_tool_pending} failed: "
                        f"{type(exc).__name__}: {str(exc)[:400]}"
                    )
                    print(f"AI_AGENT_TOOL_ERROR={LAST_AGENT_ERROR}", file=sys.stderr)
                    return None
                result_text = json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:500]}"})
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                             "content": result_text[:20000]})
