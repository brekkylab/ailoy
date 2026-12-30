"""Awaiting between Python and Rust, either of which may stop waiting for the other."""

import asyncio
import contextvars

# The `_tasks` of the `AgentRun` being stepped, where what it cancels is kept for `aclose`, after
# those of the runs it is stepped in. What a run awaits has them in its own context, and so has a
# task that starts.
_tasks = contextvars.ContextVar("ailoy_tasks", default=())


async def step(run):
    """The next output of the `AgentRun` `run`, which ends when this is cancelled."""
    token = _tasks.set((*_tasks.get(), run._tasks))
    try:
        return await run._next()
    except asyncio.CancelledError:
        # The output may have been ready, and lost: Rust does not see that cancellation.
        run._close()
        raise
    finally:
        _tasks.reset(token)


async def aclose(run):
    """Ends the `AgentRun` `run`, and waits until what that cancels is over."""
    await run._aclose()
    # What the run awaits may be what closes it, or a run in it. Waiting for the rest, which may close
    # it too, or for what waits for this, would never end.
    if any(tasks is run._tasks for tasks in _tasks.get()):
        return
    # A run may be closed from another event loop.
    loop = asyncio.get_running_loop()
    if pending := {t for t in run._tasks.copy() if t.get_loop() is loop}:
        await asyncio.wait(pending)


def _keep(task, runs):
    """Has `aclose` wait for `task`, given the `_tasks` of the runs it is in, for the innermost."""
    if runs:
        runs[-1].add(task)
        task.add_done_callback(runs[-1].discard)


def _soon(loop, callback):
    """Calls `callback` on `loop`, from any thread."""
    try:
        loop.call_soon_threadsafe(callback)
    except RuntimeError:  # The loop is closed, and what ran on it is over.
        pass


class Awaited:
    """What a Python callable returned, awaited from Rust."""

    def __init__(self, awaitable):
        self._awaitable = awaitable
        self._task = None
        self._runs = ()
        self._stopped = False

    async def run(self):
        if self._stopped:
            close = getattr(self._awaitable, "close", None) or getattr(self._awaitable, "cancel", None)
            if close is not None:
                close()
            raise asyncio.CancelledError
        self._task = asyncio.current_task()
        self._runs = _tasks.get()
        return await self._awaitable

    def stop(self, loop):
        """Cancels the await. Callable from any thread."""
        _soon(loop, self._stop)

    def _stop(self):
        self._stopped = True
        if self._task is not None:
            _keep(self._task, self._runs)
            self._task.cancel()


class Deltas:
    """A model's async iterator, read from Rust: each await gives its next delta."""

    # The event loop itself holds its tasks weakly.
    _closing = set()

    def __init__(self, iterator):
        self._iterator = iterator
        self._task = None
        self._runs = ()

    def __await__(self):
        self._task = asyncio.current_task()
        self._runs = _tasks.get()
        return (yield from self._iterator.__anext__().__await__())

    def stop(self, loop):
        """Closes the iterator, as nothing else does for a generator left at a `yield`. Callable
        from any thread."""
        if hasattr(self._iterator, "aclose"):
            _soon(loop, self._stop)

    def _stop(self):
        closing = asyncio.ensure_future(self._close())
        self._closing.add(closing)
        closing.add_done_callback(self._closing.discard)
        _keep(closing, self._runs)

    async def _close(self):
        if self._task is not None:
            # A generator still running cannot be closed.
            await asyncio.wait([self._task])
        # The event loop closes its generators itself when it shuts down.
        if not getattr(self._iterator, "ag_running", False):
            await self._iterator.aclose()
