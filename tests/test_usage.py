"""Token usage parsing: recorded Azure shapes read exactly, unknown shapes refused (never zero)."""

import json
from pathlib import Path
from typing import Any

import pytest

from runlog.core.usage import (
    request_id,
    tokens_from_chat,
    tokens_from_responses,
    tokens_from_usage,
)
from runlog.schemas import Api, Tokens

pytestmark = pytest.mark.unit

CONTRACTS = Path(__file__).parent / "fixtures" / "contracts"


def fixture(name: str) -> dict[str, Any]:
    body: dict[str, Any] = json.loads((CONTRACTS / name).read_text(encoding="utf-8"))
    return body


class TestContracts:
    def test_azure_responses_reply_from_gpt_6_1_sol(self) -> None:
        # cache_write_tokens (1316) is input written to the cache, billed as input: not cached.
        assert tokens_from_responses(fixture("azure-responses-gpt-6.1-sol.json")) == Tokens(
            input=1319, cached_input=0, output=36, reasoning=0
        )

    def test_azure_chat_reply_from_gpt_4o(self) -> None:
        assert tokens_from_chat(fixture("azure-chat-gpt-4o.json")) == Tokens(
            input=1314, cached_input=0, output=32, reasoning=0
        )

    def test_each_fixture_is_refused_by_the_other_parser(self) -> None:
        with pytest.raises(ValueError, match="prompt_tokens"):
            tokens_from_chat(fixture("azure-responses-gpt-6.1-sol.json"))
        with pytest.raises(ValueError, match="input_tokens"):
            tokens_from_responses(fixture("azure-chat-gpt-4o.json"))


class TestChat:
    def test_reads_cached_and_reasoning_details(self) -> None:
        body = {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 30},
            }
        }
        assert tokens_from_chat(body) == Tokens(input=100, cached_input=64, output=40, reasoning=30)

    @pytest.mark.parametrize(
        "details",
        [
            {},
            {"prompt_tokens_details": None, "completion_tokens_details": None},
            {"prompt_tokens_details": {}, "completion_tokens_details": {"reasoning_tokens": None}},
        ],
    )
    def test_missing_or_null_details_count_as_zero(self, details: dict[str, Any]) -> None:
        body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3, **details}}
        assert tokens_from_chat(body) == Tokens(input=7, output=3)


class TestResponses:
    def test_reads_cached_and_reasoning_details(self) -> None:
        body = {
            "usage": {
                "input_tokens": 500,
                "input_tokens_details": {"cached_tokens": 256, "cache_write_tokens": 200},
                "output_tokens": 90,
                "output_tokens_details": {"reasoning_tokens": 64},
                "total_tokens": 590,
            }
        }
        assert tokens_from_responses(body) == Tokens(
            input=500, cached_input=256, output=90, reasoning=64
        )

    def test_missing_details_count_as_zero(self) -> None:
        body = {"usage": {"input_tokens": 5, "output_tokens": 2, "input_tokens_details": None}}
        assert tokens_from_responses(body) == Tokens(input=5, output=2)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({}, r"no usage object; reply has shape \{\}"),
        ({"usage": None, "id": "x"}, r"no usage object; reply has shape \{id, usage\}"),
        ([], "reply has shape list"),
        ({"usage": {"prompt_tokens": 1}}, r"completion_tokens is not a token count.*\{prompt"),
        ({"usage": {"prompt_tokens": "12", "completion_tokens": 1}}, "prompt_tokens is not"),
        ({"usage": {"prompt_tokens": True, "completion_tokens": 1}}, "prompt_tokens is not"),
        ({"usage": {"prompt_tokens": -1, "completion_tokens": 1}}, "prompt_tokens is not"),
        ({"usage": {"prompt_tokens": 1.0, "completion_tokens": 1}}, "prompt_tokens is not"),
        (
            {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": 5}},
            "prompt_tokens_details has shape int",
        ),
        (
            {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 3}},
            "total_tokens is not input plus output",
        ),
        (
            {
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 2},
                }
            },
            "cached_input is part of input",
        ),
    ],
)
def test_unknown_chat_shapes_are_refused(body: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        tokens_from_chat(body)


def test_error_messages_name_keys_but_never_values() -> None:
    secretish = "not-a-count-" + "Q9" * 10
    with pytest.raises(ValueError) as caught:
        tokens_from_responses({"usage": {"input_tokens": secretish, "output_tokens": 1}})
    assert "input_tokens" in str(caught.value)
    assert secretish not in str(caught.value)


class TestTokensFromUsage:
    def test_chat_and_completions_read_prompt_and_completion_tokens(self) -> None:
        usage = {"prompt_tokens": 3, "completion_tokens": 2}
        assert tokens_from_usage(usage, Api.CHAT) == Tokens(input=3, output=2)
        assert tokens_from_usage(usage, Api.COMPLETIONS) == Tokens(input=3, output=2)

    def test_responses_reads_input_and_output_tokens(self) -> None:
        usage = fixture("azure-responses-gpt-6.1-sol.json")["usage"]
        assert tokens_from_usage(usage, Api.RESPONSES) == Tokens(input=1319, output=36)

    def test_other_api_has_no_known_shape(self) -> None:
        with pytest.raises(ValueError, match="no known usage shape for api 'other'"):
            tokens_from_usage({"prompt_tokens": 1, "completion_tokens": 1}, Api.OTHER)

    @pytest.mark.parametrize("api", [Api.CHAT, Api.RESPONSES])
    def test_a_non_object_usage_is_refused(self, api: Api) -> None:
        with pytest.raises(ValueError, match="usage has shape list"):
            tokens_from_usage([], api)  # type: ignore[arg-type]


class TestRequestId:
    @pytest.mark.parametrize("name", ["x-request-id", "apim-request-id", "x-ms-request-id"])
    def test_each_known_header(self, name: str) -> None:
        assert request_id({name: "req-1"}) == "req-1"

    def test_names_are_case_insensitive(self) -> None:
        assert request_id({"APIM-Request-Id": "req-2", "Content-Type": "json"}) == "req-2"

    def test_x_request_id_wins_and_empty_values_are_skipped(self) -> None:
        headers = {"x-ms-request-id": "ms", "apim-request-id": "apim", "X-Request-ID": "x"}
        assert request_id(headers) == "x"
        assert request_id({"x-request-id": "", "x-ms-request-id": "ms"}) == "ms"

    def test_none_without_a_known_header(self) -> None:
        assert request_id({"content-type": "application/json"}) is None
