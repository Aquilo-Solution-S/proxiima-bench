"""Minimal async MCP Streamable-HTTP client for the Proxiima bench host.

Speaks the same wire dialect as Proxiima's own e2e tests
(apps/proxiima-mcp/tests/end_to_end.rs): protocol 2025-03-26, bearer auth,
bare-UUID X-Proxiima-Owner bound at initialize, SSE-or-JSON responses.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-03-26"


class McpToolError(RuntimeError):
    """Tool call or resource read returned isError or a JSON-RPC error."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class McpResourceNotFoundError(McpToolError):
    """Requested resource URI does not exist or is hidden (forgotten/erased)."""


class McpProtocolError(McpToolError):
    """Unexpected MCP protocol/transport/method failure (e.g. unknown tool)."""


def _parse_response_json(response: httpx.Response) -> dict[str, Any]:
    content_type = response.headers.get("content-type", "")
    text = response.text
    if "text/event-stream" in content_type:
        # SSE spec: an event's payload is ALL its data: lines joined with \n;
        # a blank line ends the event. Line breaks are \r\n, \n, or \r ONLY —
        # str.splitlines() must not be used here: it also splits on U+2028
        # etc., which appear raw (legally) inside JSON string payloads.
        events: list[str] = []
        current: list[str] = []
        for line in re.split(r"\r\n|\r|\n", text) + [""]:
            if line.startswith("data:"):
                current.append(line[len("data:"):].lstrip(" "))
            elif not line.strip() and current:
                events.append("\n".join(current))
                current = []
        for payload in events:
            if not payload.strip():
                continue
            try:
                return json.loads(payload)
            except json.JSONDecodeError:
                continue
        raise RuntimeError(f"no JSON data frame in SSE response: {text[:400]!r}")
    if not text.strip():
        return {}
    return json.loads(text)


class ProximaMcpClient:
    """One MCP session bound to one owner (one benchmark case)."""

    def __init__(
        self,
        base_url: str,
        owner_uuid: str,
        client: httpx.AsyncClient,
    ) -> None:
        self.url = base_url
        self.owner_uuid = owner_uuid
        self.token = f"bench-v1.{owner_uuid}"
        self.session_id: str | None = None
        self._http = client
        self._ids = itertools.count(2)
        self._lock = asyncio.Lock()

    def _headers(self, with_session: bool = True) -> dict[str, str]:
        headers = {
            "Origin": "http://localhost",
            "Authorization": f"Bearer {self.token}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if with_session and self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    async def initialize(self) -> None:
        headers = self._headers(with_session=False)
        headers["X-Proxiima-Owner"] = self.owner_uuid
        response = await self._http.post(
            self.url,
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "proxima-bench", "version": "0.1"},
                },
            },
        )
        response.raise_for_status()
        self.session_id = response.headers.get("Mcp-Session-Id")
        if not self.session_id:
            raise RuntimeError("initialize returned no Mcp-Session-Id")
        _parse_response_json(response)
        note = await self._http.post(
            self.url,
            headers=self._headers(),
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        note.raise_for_status()

    async def _post_session_jsonrpc(self, payload: dict[str, Any]) -> httpx.Response:
        """Send a session-bound JSON-RPC POST, re-initializing under lock on HTTP 404.

        Per MCP Streamable HTTP spec, an idle server session expires and returns
        HTTP 404. Serializing re-initialization under `_init_lock` ensures
        concurrent callers on the same owner share one fresh session without
        sending a sessionless POST while refresh is in flight.
        """
        if not self.session_id:
            async with self._lock:
                if not self.session_id:
                    await self.initialize()
        used_session = self.session_id
        response = await self._http.post(
            self.url, headers=self._headers(), json=payload
        )
        if response.status_code == 404:
            async with self._lock:
                if self.session_id == used_session or not self.session_id:
                    self.session_id = None
                    await self.initialize()
            response = await self._http.post(
                self.url, headers=self._headers(), json=payload
            )
        response.raise_for_status()
        return response

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call one tool; returns the parsed typed output object."""
        request_id = next(self._ids)
        response = await self._post_session_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        payload = _parse_response_json(response)
        if "error" in payload:
            err = payload["error"]
            code = err.get("code") if isinstance(err, dict) else None
            msg = f"{name}: {err}"
            # -32700 parse error, -32601 method not found, -32603 internal error are
            # protocol/server failures. -32600/-32602 carry tool input/domain
            # validation errors (e.g. rmcp returns -32600 for layering violations).
            if code in (-32700, -32601, -32603):
                raise McpProtocolError(msg, code=code)
            raise McpToolError(msg, code=code)
        result = payload.get("result", {})
        if result.get("isError"):
            text_err = json.dumps(result)[:800]
            if "unknown tool" in text_err.lower():
                raise McpProtocolError(f"{name}: {text_err}")
            raise McpToolError(f"{name}: {text_err}")
        structured = result.get("structuredContent")
        if structured is not None:
            return structured
        for item in result.get("content", []):
            if item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except json.JSONDecodeError:
                    return {"text": item["text"]}
        return result

    async def read_resource(self, uri: str) -> dict[str, Any]:
        """Read a JSON MCP resource via `resources/read`."""
        request_id = next(self._ids)
        response = await self._post_session_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "resources/read",
                "params": {"uri": uri},
            }
        )
        payload = _parse_response_json(response)
        if "error" in payload:
            err = payload["error"]
            code = err.get("code") if isinstance(err, dict) else None
            err_text = json.dumps(err) if isinstance(err, dict) else str(err)
            # Standard JSON-RPC parse/method/internal errors MUST never be
            # misclassified as resource-not-found (e.g. -32601 "method not found").
            if code in (-32700, -32601, -32603):
                raise McpProtocolError(f"resources/read {uri}: {err_text}", code=code)
            lower = err_text.lower()
            if code == -32002 or any(
                tok in lower for tok in ("not found", "not_found", "forgotten", "erased")
            ):
                raise McpResourceNotFoundError(f"resources/read {uri}: {err_text}", code=code)
            raise McpProtocolError(f"resources/read {uri}: {err_text}", code=code)
        contents = (payload.get("result") or {}).get("contents") or []
        for item in contents:
            text = item.get("text")
            if isinstance(text, str):
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"text": text}
        raise McpProtocolError(f"resources/read {uri}: empty contents in {payload!r}")

    async def close(self) -> None:
        if self.session_id:
            try:
                await self._http.delete(self.url, headers=self._headers())
            except httpx.HTTPError:
                pass
            self.session_id = None
