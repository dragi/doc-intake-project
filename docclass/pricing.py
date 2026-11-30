"""Per-request cost from the API's usage numbers.

Prices are USD per million tokens (Claude API list prices, November 2026). Thinking
tokens are billed as output and are already included in usage.output_tokens. Requests
sent through the Message Batches API cost half on every token type.
"""

from __future__ import annotations

from dataclasses import dataclass

BATCH_DISCOUNT = 0.5


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_write: float  # 5-minute TTL write, 1.25x input
    cache_read: float


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01),
    # Possible refusal-fallback targets; listed so a fallback response is still priced.
    "claude-opus-5": Price(input=5.00, output=25.00, cache_write=6.25, cache_read=0.50),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_write=6.25, cache_read=0.50),
}


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    *,
    batch: bool = False,
) -> float | None:
    """Cost of one request, or None for a model without a known price."""
    price = PRICES.get(model)
    if price is None:
        return None
    return (
        (
            input_tokens * price.input
            + output_tokens * price.output
            + cache_write_tokens * price.cache_write
            + cache_read_tokens * price.cache_read
        )
        / 1_000_000
        * (BATCH_DISCOUNT if batch else 1.0)
    )
