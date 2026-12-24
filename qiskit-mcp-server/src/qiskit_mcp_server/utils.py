# This code is part of Qiskit.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Utility functions for the Qiskit MCP server.

This module provides the `with_sync` decorator for creating dual async/sync APIs.

Synchronous Execution
---------------------
All async functions decorated with `@with_sync` can be called synchronously
via the `.sync` attribute:

    from qiskit_mcp_server.transpiler import transpile_circuit

    # Async usage (in async context)
    result = await transpile_circuit(qasm_str, optimization_level=2)

    # Sync usage (in sync context, Jupyter notebooks, DSPy, etc.)
    result = transpile_circuit.sync(qasm_str, optimization_level=2)

The sync wrapper handles event loop management automatically, including
event loops that are already running, as in Jupyter notebooks.
"""

import asyncio
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import Any, TypeVar


F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Helper to run async functions synchronously.

    This handles both cases:
    - Running in a Jupyter notebook or other environment with an existing event loop
    - Running in a standard Python script without an event loop
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No running event loop: run the coroutine on a new one
        return asyncio.run(coro)
    # A loop is already running (e.g., Jupyter) and cannot be re-entered,
    # so run the coroutine on its own loop in a worker thread
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def with_sync(func: F) -> F:
    """Decorator that adds a `.sync` attribute to async functions for synchronous execution.

    Usage:
        @with_sync
        async def my_async_function(arg: str) -> Dict[str, Any]:
            ...

        # Async call
        result = await my_async_function("hello")

        # Sync call
        result = my_async_function.sync("hello")
    """

    @wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        return _run_async(func(*args, **kwargs))

    func.sync = sync_wrapper  # type: ignore[attr-defined]
    return func
