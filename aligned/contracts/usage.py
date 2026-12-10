# Lets a model report what a prediction cost, e.g. from the token usage of an LLM response.
#
# ```python
# from aligned.contracts import record_cost
#
# async def summarize(features: pl.DataFrame) -> list[str]:
#     response = await client.messages.create(...)
#     record_cost(response.usage.input_tokens * 3e-6 + response.usage.output_tokens * 15e-6)
#     return [response.content[0].text]
# ```
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_recorded: ContextVar[list[float] | None] = ContextVar(
    "aligned_recorded_cost", default=None
)


def record_cost(amount: float) -> None:
    """
    Adds to the cost of the running prediction call, which is spread evenly over its rows
    in the output's `Cost` field. Does nothing when called outside of `predict`.
    """
    recorded = _recorded.get()
    if recorded is not None:
        recorded.append(float(amount))


@contextmanager
def collect_costs() -> Iterator[list[float]]:
    "Collects the costs recorded while the context is open."
    recorded: list[float] = []
    token = _recorded.set(recorded)
    try:
        yield recorded
    finally:
        _recorded.reset(token)
