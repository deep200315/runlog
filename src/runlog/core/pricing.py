"""The USD cost of one call from its token counts and the deployment's price."""

from runlog.schemas import UNPRICED, Price, Tokens


def cost_usd(tokens: Tokens, price: Price | None) -> tuple[float | None, str | None]:
    """Return (cost, None), or (None, "unpriced") when no price is known.

    Cached input is part of input and is billed at the cached rate (the input rate when the
    price has none). Reasoning tokens are part of output, so they are not added again.
    """
    if price is None:
        return None, UNPRICED
    cached_rate = price.input_per_mtok
    if price.cached_input_per_mtok is not None:
        cached_rate = price.cached_input_per_mtok
    usd = (
        (tokens.input - tokens.cached_input) * price.input_per_mtok
        + tokens.cached_input * cached_rate
        + tokens.output * price.output_per_mtok
    ) / 1e6
    return usd, None
