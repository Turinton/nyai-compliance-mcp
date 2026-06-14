"""
Thread-safe progress reporter for streaming tool execution updates via SSE.

The tool runs in a thread (blocking DSPy calls) and puts events into the queue
using the event loop. The SSE endpoint reads from the queue asynchronously.
"""
import asyncio
import time
from typing import Any, Optional


class ProgressReporter:
    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self._queue: asyncio.Queue = asyncio.Queue()
        self._done = False

    # ── Called from tool thread (sync context) ─────────────────────────────────

    def update(self, message: str, **data: Any) -> None:
        """Send a progress event from a worker thread."""
        event = {"type": "progress", "message": message, "ts": time.time(), **data}
        self._loop.call_soon_threadsafe(self._queue.put_nowait, event)

    def finish(self, result_data: dict) -> None:
        """Signal completion with the final result."""
        event = {"type": "result", "ts": time.time(), **result_data}
        self._loop.call_soon_threadsafe(self._queue.put_nowait, event)
        self._loop.call_soon_threadsafe(self._queue.put_nowait, None)  # sentinel

    def error(self, message: str) -> None:
        """Signal an error."""
        event = {"type": "error", "message": message, "ts": time.time()}
        self._loop.call_soon_threadsafe(self._queue.put_nowait, event)
        self._loop.call_soon_threadsafe(self._queue.put_nowait, None)

    # ── Called from async SSE handler ─────────────────────────────────────────

    async def __aiter__(self):
        """Async iterator — yields events until sentinel None is received."""
        while True:
            event = await self._queue.get()
            if event is None:
                break
            yield event
