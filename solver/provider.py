"""Chat Completions transport. A custom executable can adapt any other model API."""

from pathlib import Path
import json
import math
import re
import shlex
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


NEURALDEEP = "https://api.neuraldeep.ru/v1"
DEFAULT_MODEL = "qwen3.6-35b-a3b"


def parse_response(text):
    """Reject ambiguous fields and non-finite numbers before they enter the experiment."""
    def fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate key in planner response")
            result[key] = value
        return result

    def finite(raw):
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError("Non-finite number in planner response")
        return number

    def integer(raw):
        # Bound conversions in downstream floating-point checks such as isfinite.
        if len(raw.lstrip("-")) > 308:
            raise ValueError("Oversized integer in planner response")
        return int(raw)

    try:
        obj = json.loads(text, object_pairs_hook=fields, parse_constant=finite, parse_float=finite, parse_int=integer)
    except RecursionError as exc:
        raise ValueError("Planner response is too deeply nested") from exc
    if not isinstance(obj, dict):
        raise ValueError("Model must return one JSON object")
    return obj


def token_usage(calls, attempts):
    """Count only what the transport reported. A missing count is not a zero."""
    result = {"requests": attempts, "responses_with_metadata": len(calls)}
    for name in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        counts = [row[name] for row in calls if type(row.get(name)) is int and row[name] >= 0]
        result[name] = {"known_sum": sum(counts) if counts else None, "known_requests": len(counts),
                        "missing_requests": attempts - len(counts)}
    return result


def _text_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(
            isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            for part in content):
        return "".join(part["text"] for part in content)
    raise ValueError("Expected text in the planner reply")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(request, deadline):
    opener = build_opener(NoRedirect())
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Solver budget exhausted before model call")
        try:
            with opener.open(request, timeout=min(120, remaining)) as stream:
                return parse_response(stream.read())
        except HTTPError as exc:
            delay = exc.headers.get("Retry-After", "")
            if (
                exc.code == 429
                and attempt == 0
                and delay.isdigit()
                and int(delay) + 1 < deadline - time.monotonic()
            ):
                exc.close()
                time.sleep(int(delay) + 1)
                continue
            raise RuntimeError(f"Model API returned HTTP {exc.code}") from None
        except URLError:
            raise RuntimeError("Cannot reach the configured model API") from None


class Chat:
    def __init__(self, model, url, key, command=None, effort=None, trace_dir=None, command_timeout=120):
        parts = urlsplit(url)
        if (
            (
                parts.scheme != "https"
                and not (parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1", "::1"})
            )
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Use an HTTPS base URL or a loopback HTTP endpoint")
        self.model, self.url, self.key = model, url.rstrip("/"), key
        self.command, self.effort = command, effort
        self.command_timeout = command_timeout
        self.calls = []
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.sequence = 0
        if self.trace_dir:
            self.trace_dir.mkdir(exist_ok=False)

    def journal(self, suffix, data):
        if self.trace_dir is None:
            return
        path = self.trace_dir / f"{self.sequence:04d}.{suffix}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(path)

    def ask(self, messages, deadline):
        payload = {"model": self.model, "messages": messages, "max_tokens": 4096}
        if self.effort:
            payload["reasoning_effort"] = self.effort
        self.sequence += 1
        self.journal("request", payload)
        started = time.monotonic()
        result = {"status": "error", "content": None}
        try:
            obj = self.complete(payload, deadline, result)
            result["status"] = "ok"
            return obj
        except Exception as exc:
            result["error_type"] = type(exc).__name__
            raise
        finally:
            result["elapsed_s"] = time.monotonic() - started
            self.journal("result", result)

    def complete(self, payload, deadline, result):
        encoded = json.dumps(payload, ensure_ascii=False).encode()
        timeout = min(self.command_timeout if self.command else 120, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("Solver budget exhausted before model call")
        started = time.monotonic()
        if self.command:
            proc = subprocess.run(
                shlex.split(self.command), input=encoded, capture_output=True, timeout=timeout
            )
            if proc.returncode:
                raise RuntimeError(f"Model adapter exited with status {proc.returncode}")
            response = parse_response(proc.stdout)
        else:
            headers = {"Content-Type": "application/json"}
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            request = Request(self.url + "/chat/completions", data=encoded, headers=headers)
            response = post_json(request, deadline)
        if not isinstance(response, dict) or "error" in response or not response.get("choices"):
            raise RuntimeError("Model API returned no completion")
        choices = response["choices"]
        if not isinstance(choices, list) or not isinstance(choices[0], dict):
            raise ValueError("Malformed planner choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Malformed planner message")
        usage = response.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        def count(obj, key):
            v = obj.get(key) if isinstance(obj, dict) else None
            return v if type(v) is int and v >= 0 else None
        reasoning_tokens = count(usage.get("completion_tokens_details"), "reasoning_tokens")
        raw = message.get("content")
        reason = choice.get("finish_reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("Malformed finish reason")
        self.calls.append(
            {
                "model": response["model"] if isinstance(response.get("model"), str) else self.model,
                "elapsed_s": time.monotonic() - started,
                "finish_reason": reason,
                "prompt_tokens": count(usage, "prompt_tokens"),
                "completion_tokens": count(usage, "completion_tokens"),
                "reasoning_tokens": reasoning_tokens,
                "reasoning_observed": bool(
                    message.get("reasoning_content")
                    or message.get("reasoning")
                    or reasoning_tokens
                    or (isinstance(raw, str) and "<think>" in raw)
                ),
            }
        )
        result["metadata"] = self.calls[-1]
        content = _text_content(raw)
        content = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S).strip()
        result["content"] = content
        if reason in ("length", "content_filter", "tool_calls"):
            raise ValueError("Incomplete planner completion")
        if content.startswith("```") and content.endswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
        return parse_response(content)
