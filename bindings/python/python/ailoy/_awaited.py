"""Awaiting what a Python callable returned from Rust, which may stop waiting for it."""

import asyncio


class Awaited:
    def __init__(self, awaitable):
        self._awaitable = awaitable
        self._task = None
        self._stopped = False

    async def run(self):
        if self._stopped:
            close = getattr(self._awaitable, "close", None) or getattr(self._awaitable, "cancel", None)
            if close is not None:
                close()
            raise asyncio.CancelledError
        self._task = asyncio.current_task()
        return await self._awaitable

    def stop(self, loop):
        """Cancels the await. Callable from any thread."""
        try:
            loop.call_soon_threadsafe(self._stop)
        except RuntimeError:  # The loop is closed, and what ran on it is over.
            pass

    def _stop(self):
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
