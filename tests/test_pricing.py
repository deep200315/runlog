import pytest

from runlog.core.pricing import cost_usd
from runlog.schemas import UNPRICED, Price, Tokens

pytestmark = pytest.mark.unit


def test_no_price_means_unpriced() -> None:
    assert cost_usd(Tokens(input=1000, output=10), None) == (None, UNPRICED)


def test_input_and_output_are_billed_per_million() -> None:
    price = Price(input_per_mtok=2.0, output_per_mtok=8.0)
    cost, reason = cost_usd(Tokens(input=1_000_000, output=500_000), price)
    assert reason is None
    assert cost == pytest.approx(2.0 + 4.0)


def test_cached_input_uses_the_cached_rate() -> None:
    price = Price(input_per_mtok=2.0, output_per_mtok=8.0, cached_input_per_mtok=0.5)
    cost, _ = cost_usd(Tokens(input=1_000_000, cached_input=400_000), price)
    assert cost == pytest.approx(600_000 * 2.0 / 1e6 + 400_000 * 0.5 / 1e6)


def test_cached_input_without_a_cached_rate_is_billed_as_input() -> None:
    price = Price(input_per_mtok=2.0, output_per_mtok=8.0)
    cost, _ = cost_usd(Tokens(input=1_000_000, cached_input=400_000), price)
    assert cost == pytest.approx(2.0)


def test_a_free_cache_is_free_not_billed_as_input() -> None:
    price = Price(input_per_mtok=2.0, output_per_mtok=8.0, cached_input_per_mtok=0.0)
    cost, _ = cost_usd(Tokens(input=1_000_000, cached_input=1_000_000), price)
    assert cost == 0.0


def test_reasoning_is_part_of_output_and_not_billed_twice() -> None:
    price = Price(input_per_mtok=0.0, output_per_mtok=10.0)
    with_reasoning, _ = cost_usd(Tokens(output=1_000_000, reasoning=900_000), price)
    without, _ = cost_usd(Tokens(output=1_000_000), price)
    assert with_reasoning == without == pytest.approx(10.0)


def test_zero_tokens_cost_zero_when_priced() -> None:
    assert cost_usd(Tokens(), Price(input_per_mtok=1.0, output_per_mtok=1.0)) == (0.0, None)
