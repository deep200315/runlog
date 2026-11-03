"""Token usage and request ids from OpenAI-compatible replies.

An unknown shape raises ValueError naming the keys it saw; it is never counted as zero tokens.
"""

from collections.abc import Mapping
from typing import Any

from runlog.schemas import Api, Tokens

REQUEST_ID_HEADERS = ("x-request-id", "apim-request-id", "x-ms-request-id")


def _shape(value: Any) -> str:
    if isinstance(value, Mapping):
        return "{" + ", ".join(sorted(str(k) for k in value)) + "}"
    return type(value).__name__


def _count(usage: Mapping[str, Any], key: str, where: str) -> int:
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}.{key} is not a token count; {where} has shape {_shape(usage)}")
    return value


def _detail(usage: Mapping[str, Any], details_key: str, key: str, where: str) -> int:
    """An optional count inside a details object; a missing or null object or count is 0."""
    details = usage.get(details_key)
    if details is None:
        return 0
    if not isinstance(details, Mapping):
        raise ValueError(f"{where}.{details_key} has shape {_shape(details)}, not an object")
    if details.get(key) is None:
        return 0
    return _count(details, key, f"{where}.{details_key}")


def _check_total(usage: Mapping[str, Any], tokens: Tokens, where: str) -> Tokens:
    if "total_tokens" in usage and usage["total_tokens"] is not None:
        total = _count(usage, "total_tokens", where)
        if total != tokens.input + tokens.output:
            raise ValueError(f"{where}.total_tokens is not input plus output tokens")
    return tokens


def _usage_object(body: Any, api: str) -> Mapping[str, Any]:
    if not isinstance(body, Mapping):
        raise ValueError(f"{api} reply has shape {_shape(body)}, not an object")
    usage = body.get("usage")
    if not isinstance(usage, Mapping):
        raise ValueError(f"{api} reply has no usage object; reply has shape {_shape(body)}")
    return usage


def _chat_usage(usage: Mapping[str, Any]) -> Tokens:
    where = "usage"
    if not isinstance(usage, Mapping):
        raise ValueError(f"chat usage has shape {_shape(usage)}, not an object")
    tokens = Tokens(
        input=_count(usage, "prompt_tokens", where),
        cached_input=_detail(usage, "prompt_tokens_details", "cached_tokens", where),
        output=_count(usage, "completion_tokens", where),
        reasoning=_detail(usage, "completion_tokens_details", "reasoning_tokens", where),
    )
    return _check_total(usage, tokens, where)


def _responses_usage(usage: Mapping[str, Any]) -> Tokens:
    where = "usage"
    if not isinstance(usage, Mapping):
        raise ValueError(f"responses usage has shape {_shape(usage)}, not an object")
    # input_tokens_details.cache_write_tokens (Azure) counts tokens written to the cache: they
    # are billed as normal input, not as cached input, so they are not read here.
    tokens = Tokens(
        input=_count(usage, "input_tokens", where),
        cached_input=_detail(usage, "input_tokens_details", "cached_tokens", where),
        output=_count(usage, "output_tokens", where),
        reasoning=_detail(usage, "output_tokens_details", "reasoning_tokens", where),
    )
    return _check_total(usage, tokens, where)


def tokens_from_chat(body: Mapping[str, Any]) -> Tokens:
    """Tokens of a /chat/completions reply body."""
    return _chat_usage(_usage_object(body, "chat"))


def tokens_from_responses(body: Mapping[str, Any]) -> Tokens:
    """Tokens of a /responses reply body."""
    return _responses_usage(_usage_object(body, "responses"))


def tokens_from_usage(usage: Mapping[str, Any], api: Api) -> Tokens:
    """Tokens of a bare usage object, read the way `api` reports them."""
    if api in (Api.CHAT, Api.COMPLETIONS):
        return _chat_usage(usage)
    if api is Api.RESPONSES:
        return _responses_usage(usage)
    raise ValueError(f"no known usage shape for api {api.value!r}")


def request_id(headers: Mapping[str, str]) -> str | None:
    """The provider's request id from reply headers (names compared case-insensitively)."""
    lowered = {k.lower(): v for k, v in headers.items()}
    for name in REQUEST_ID_HEADERS:
        if lowered.get(name):
            return lowered[name]
    return None
