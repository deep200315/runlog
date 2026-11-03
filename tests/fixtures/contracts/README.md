# Contract fixtures

Reply bodies the token parser in `runlog.core.usage` must read exactly. Both come from real calls
made earlier for `08-agentic-rl-small-model` (its `.arl/frontier/` smoke records). Only token
numbers and field names were taken from those records: no ids, reply text, hosts or headers.

## `azure-responses-gpt-6.1-sol.json` (Azure `/responses`, gpt-6.1-sol)

- Recorded: the whole `usage` object, field names and numbers as the provider sent them:
  `input_tokens` 1319, `input_tokens_details.cached_tokens` 0,
  `input_tokens_details.cache_write_tokens` 1316, `output_tokens` 36,
  `output_tokens_details.reasoning_tokens` 0, `total_tokens` 1355.
- Documented shape: `object`, `status` and the `output` message, written from the Responses API
  reference with the text replaced by `[redacted]` and the ids left out.
- What it pins: Azure's `cache_write_tokens` (tokens written to the prompt cache) are billed as
  plain input, so the parser reads 0 cached input tokens here, not 1316.

## `azure-chat-gpt-4o.json` (Azure `/chat/completions`, gpt-4o)

- Recorded: `usage.prompt_tokens` 1314 and `usage.completion_tokens` 32. The smoke record kept
  only these two numbers.
- Documented shape: everything else, from OpenAI's chat-completions reference: `total_tokens`
  (their sum), the `prompt_tokens_details` and `completion_tokens_details` objects (zeros), and
  the `choices` message with its text replaced by `[redacted]`. `created` is 0 and the id is left
  out.
