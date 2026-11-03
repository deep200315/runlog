"""Redaction: private URL hosts, key-like strings and given secret values never reach a record.

Fake keys are assembled at run time, so this file itself passes `runlog scan`.
"""

import uuid
from pathlib import Path

import pytest

from runlog.core.redact import (
    REDACTED,
    REDACTED_HOST,
    Redactor,
    key_like_kinds,
    load_env_values,
    private_hosts,
)

pytestmark = pytest.mark.unit

PUBLIC = frozenset({"github.com", "arxiv.org", "openai.com"})

FAKE_OPENAI = "sk-" + "proj-" + "Ab3" * 8
FAKE_HF = "hf_" + "Xy7" * 8
FAKE_TOKEN = "eyJ" + "hbGciOi" * 4
FAKE_HEX32 = "9f" * 16
FAKE_B64_84 = ("Q2x" * 27) + "9Zk"  # 84 base64 characters: upper, lower and digits

SHA256 = "ab" * 32
GIT_SHA = "1c" * 20
UUID = str(uuid.UUID(int=0x1234_5678_9ABC_4DEF_8123_4567_89AB_CDEF))


def redact(s: str, secrets: tuple[str, ...] = ()) -> str:
    return Redactor(secrets, public_hosts=PUBLIC).text(s)


class TestHosts:
    def test_private_host_becomes_placeholder_and_path_stays(self) -> None:
        assert redact("GET https://myres.openai.azure.com/openai/v1/responses failed") == (
            f"GET https://{REDACTED_HOST}/openai/v1/responses failed"
        )

    def test_public_host_is_kept(self) -> None:
        assert redact("see https://github.com/org/repo") == "see https://github.com/org/repo"

    def test_public_match_is_exact_not_by_suffix(self) -> None:
        assert redact("https://api.openai.com/v1") == f"https://{REDACTED_HOST}/v1"
        assert redact("https://evil-github.com/x") == f"https://{REDACTED_HOST}/x"

    def test_host_match_ignores_case_and_a_sentence_full_stop(self) -> None:
        assert redact("Read https://ArXiv.org.") == "Read https://ArXiv.org."
        assert redact("Called http://10.0.0.7.") == f"Called http://{REDACTED_HOST}."

    def test_port_is_kept_and_userinfo_is_redacted(self) -> None:
        assert redact("http://user:pw@localhost:8000/x") == (
            f"http://{REDACTED}@{REDACTED_HOST}:8000/x"
        )
        assert redact("https://u@github.com/x") == f"https://{REDACTED}@github.com/x"

    def test_any_scheme_and_several_urls(self) -> None:
        assert redact("wss://a.example/s and s3://bucket/key") == (
            f"wss://{REDACTED_HOST}/s and s3://{REDACTED_HOST}/key"
        )

    def test_azure_host_is_redacted_with_the_default_settings(self) -> None:
        out = Redactor().text("https://x.openai.azure.com/openai/v1 https://arxiv.org/abs/1")
        assert out == f"https://{REDACTED_HOST}/openai/v1 https://arxiv.org/abs/1"

    def test_redaction_is_idempotent(self) -> None:
        once = redact(f"http://u:p@h.example:1/x Bearer {FAKE_TOKEN} {FAKE_HEX32}")
        assert redact(once) == once
        assert private_hosts(once, PUBLIC) == 0
        assert key_like_kinds(once) == []

    def test_private_hosts_counts_only_unredacted_private_hosts(self) -> None:
        line = f"https://github.com/a https://h.example/b https://{REDACTED_HOST}/c ftp://x.y"
        assert private_hosts(line, PUBLIC) == 2


class TestKeys:
    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            (f"key {FAKE_OPENAI} end", "openai-key"),
            (f"token={FAKE_HF}", "hf-token"),
            (f"Authorization: Bearer {FAKE_TOKEN}", "bearer-token"),
            (f'{{"api-key": "{FAKE_TOKEN}"}}', "api-key-value"),
            (f"AZURE_GPT4O_API_KEY={FAKE_TOKEN}", "api-key-value"),
            (f"x-api-key: {FAKE_TOKEN}", "api-key-value"),
            (f"authorization='Basic {FAKE_TOKEN}'", "api-key-value"),
            (f"key {FAKE_HEX32} end", "azure-key-hex"),
            (f"key_{FAKE_HEX32.upper()}", "azure-key-hex"),
            (f"key {FAKE_B64_84} end", "azure-key-base64"),
        ],
    )
    def test_key_like_strings_are_found_and_redacted(self, text: str, kind: str) -> None:
        assert kind in key_like_kinds(text)
        out = redact(text)
        assert REDACTED in out
        assert key_like_kinds(out) == []
        for fake in (FAKE_OPENAI, FAKE_HF, FAKE_TOKEN, FAKE_HEX32, FAKE_B64_84):
            assert fake not in out and fake.upper() not in out

    def test_bearer_keeps_its_scheme_word(self) -> None:
        assert redact(f"Authorization: Bearer {FAKE_TOKEN}") == f"Authorization: Bearer {REDACTED}"

    @pytest.mark.parametrize(
        "text",
        [
            f"sha256:{SHA256}",
            f"commit {GIT_SHA}",
            f"run {UUID}",
            f"prefix{FAKE_HEX32}",  # not a whole word
            "9f" * 15,  # 30 hex characters
            "a" * 84,  # 84 characters without digits or upper case
            "f" + FAKE_B64_84,  # 85 characters
            "api_key=short",
            "the task-runner ran a risk-assessment step",
            "authorization: required for every route",
        ],
    )
    def test_digests_shas_uuids_and_prose_are_left_alone(self, text: str) -> None:
        assert key_like_kinds(text) == []
        assert redact(text) == text


class TestSecrets:
    def test_given_secret_values_are_removed_verbatim(self) -> None:
        secret = "s3cr3t-value-" + "Zq" * 6
        assert redact(f"a {secret} b{secret}c", secrets=(secret,)) == (f"a {REDACTED} b{REDACTED}c")

    def test_a_secret_containing_another_is_removed_whole(self) -> None:
        short, long = "abcd" * 3, "abcd" * 3 + "-tail-1234"
        assert redact(f"x {long} y {short}", secrets=(short, long)) == f"x {REDACTED} y {REDACTED}"

    def test_empty_secrets_are_ignored(self) -> None:
        assert redact("plain text", secrets=("",)) == "plain text"


class TestJson:
    def test_walks_dicts_and_lists_and_keeps_other_types(self) -> None:
        value = {
            "error": f"401 from https://h.example/v1 with {FAKE_HEX32}",
            "nested": [{"url": "https://github.com/x"}, 3, 1.5, None, True],
            f"https://k.example/{FAKE_HEX32}": 1,
        }
        assert Redactor(public_hosts=PUBLIC).json(value) == {
            "error": f"401 from https://{REDACTED_HOST}/v1 with {REDACTED}",
            "nested": [{"url": "https://github.com/x"}, 3, 1.5, None, True],
            f"https://{REDACTED_HOST}/{REDACTED}": 1,
        }


class TestLoadEnvValues:
    def test_reads_values_only_and_skips_blanks_comments_and_public_names(
        self, tmp_path: Path
    ) -> None:
        env = tmp_path / ".env"
        env.write_text(
            "# a comment\n"
            "\n"
            "AZURE_X_BASE_URL=https://res-one.openai.azure.com/openai/v1\n"
            f'AZURE_X_API_KEY="{FAKE_HEX32}"\n'
            f"export AZURE_Y_API_KEY='{FAKE_B64_84}'  # trailing comment\n"
            f"AZURE_Z_API_KEY={FAKE_TOKEN} # inline comment\n"
            "AZURE_X_DEPLOYMENT=gpt-4o-mini-2024\n"
            "AZURE_X_MODEL=some-model-name\n"
            "SHORT=1\n"
            "EMPTY=\n"
            "no equals sign here\n",
            encoding="utf-8",
        )
        values = load_env_values(env)
        assert values == [
            "https://res-one.openai.azure.com/openai/v1",
            "res-one.openai.azure.com",
            FAKE_HEX32,
            FAKE_B64_84,
            FAKE_TOKEN,
        ]
        assert not any("AZURE_" in v for v in values)
