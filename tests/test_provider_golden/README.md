# Provider correctness cases

Run `uv run pytest tests/test_provider_golden.py`.

The fixed JSON/SSE inputs come from pinned Goose, Fantasy, ReqLLM, and official
SDK cases. Expected behavior is written as ordinary Python `assert` statements,
following the upstream tests. All sources use the same arrange, act, assert
pattern:

1. Queue the case's numbered response bodies on the existing `FakeService`.
2. Call Republic's public `chat()` or `stream()` API.
3. Assert the case's expected text, decoded calls, usage, or round-trip fields.

Goose's format tests use constructed protocol inputs and explicit assertions.
Fantasy uses VCR recordings as HTTP inputs and checks Portuguese greetings,
weather calls and results, and parallel arithmetic tools. Its original checks
are kept in the corresponding tests, with additional checks for decoded args,
finish reasons, unique call IDs, and the outgoing tool-result fields.

Fantasy's VCR also matches requests. Native assertions retain checks for HTTP
method and URL, prompts, model, token limit, streaming options, tool declarations
and choice, and the complete replayed assistant calls and caller tool outputs.
Gemini call signatures are checked against the recorded input, so a signature
lost from both the stream events and final response cannot pass unnoticed.

The three Fantasy tests are parametrized with native pytest fixtures over four
API formats and ordinary/streaming calls, giving 24 cases. Goose contributes 14
focused cases; usage variants use native `pytest.mark.parametrize`.
All 38 migrated cases use ordinary assertions, including signature fragments
and Responses keepalive events followed by the `[DONE]` terminal marker.

`respond()` shares the chat/stream mechanics. For streaming it checks the
terminal `Completed`, accumulated text and reasoning, ready tool calls, and
that usage deltas sum to the final usage. Each test supplies its own expected
values from the source assertions. Token totals are explicit expected numbers,
and signatures and decoded tool arguments are asserted directly. Generated
Gemini call IDs are checked for identity and uniqueness within the conversation.

Tool outputs are supplied by the test caller, as required by Republic's API.
Thinking and redacted-thinking cases make a second request to check that the
preserved provider blocks are sent back correctly. These steps are explicit
in the tests. No provider keys or network requests are needed.

## Sources and adaptations

Fantasy is pinned to
[`b0fadc9ae2e7da81a5d0262563d3ced9b594bd75`](https://github.com/charmbracelet/fantasy/tree/b0fadc9ae2e7da81a5d0262563d3ced9b594bd75/providertests).
The 24 cases extract **all interactions** from each of `simple.yaml`,
`tool.yaml`, `multi_tool.yaml`, and their `_streaming` counterparts:

| Format | Original cassette directory under `providertests/testdata/` |
| --- | --- |
| `chat` | `TestOpenAICommon/openai-gpt-4o-mini` |
| `responses` | `TestOpenAIResponsesCommon/openai-gpt-4o-mini` |
| `messages` | `TestAnthropicCommon/claude-sonnet-4` |
| `gemini` | `TestGoogleCommon/gemini-2.5-flash` |


Goose is pinned to
[`9560429ff982bbfecec5094963e5f34696b63a1c`](https://github.com/block/goose/tree/9560429ff982bbfecec5094963e5f34696b63a1c/crates/goose-provider-types/src/formats).
The 14 cases adapt tests in that directory:

| Case suffix | Source file | Original test |
| --- | --- | --- |
| `chat_length` | `openai.rs` | `test_response_to_message_marks_length_finish_reason` |
| `chat_empty_arguments` | `openai.rs` | `test_response_to_message_empty_argument` |
| `messages_cache_write` | `anthropic.rs` | `test_parse_text_response` |
| `messages_unsigned_thinking` | `anthropic.rs` | `test_parse_unsigned_thinking_response` |
| `messages_thinking_streaming` | `anthropic.rs` | `test_streaming_thinking_and_text` |
| `messages_redacted_streaming` | `anthropic.rs` | `test_streaming_redacted_thinking` |
| `messages_parallel_streaming` | `anthropic.rs` | `test_streaming_reassembles_interleaved_parallel_tool_calls` |
| `messages_cache_streaming` | `anthropic.rs` | `test_streaming_preserves_cache_tokens_through_delta_merge` |
| `gemini_cached` | `google.rs` | `test_get_usage_with_cached_content` |
| `gemini_thinking_usage` | `google.rs` | `test_get_usage_includes_thinking_tokens` |
| `gemini_signature` | `google.rs` | `test_thought_signature_roundtrip` |
| `responses_keepalive_streaming` | `openai_responses.rs` | `test_responses_stream_ignores_keepalive_event` |
| `responses_refusal` | `openai_responses.rs` | `test_refusal_content_block_deserializes_in_non_streaming_response` |
| `responses_call_id` | `openai_responses.rs` | `test_responses_api_to_message_uses_call_id_for_tool_request_id` |


JSON bodies are pretty-printed; SSE response bodies retain the recorded data
and event order. Cassette timings and transport headers are omitted. Requests
use Republic's native field mappings, such as Chat's `max_completion_tokens`
and Anthropic's `is_error: false` on tool results. Chat omits `strict: false`,
and Responses does not add `store: false`. Gemini uses `parametersJsonSchema`,
omits the optional system-instruction role and generated call IDs, and wraps
tool output as `output` rather than Fantasy's `result`.

Goose's line-based streams gain SSE blank-line separators. The Gemini usage
cases keep their original usage-only payloads. The signature case replays the
source's shell/read calls, caller tool outputs, the later `echo` call with
`sig_456`, and the final `Done!` response. Assertions check the two distinct
signatures in the third outgoing request. Republic retains signatures attached
to individual calls; Goose's inherited-signature policy is outside this case.
Refusals use Republic's `refusal` field.

Two Goose cases cover behavior that required implementation fixes:

- `messages_thinking_streaming` constructs two signature fragments and expects
  `sig_abc123`. The Messages parser accumulates signatures within each thinking
  block, preserving both fragmented and single-event signatures for replay.
  This follows Goose and the official
  [Go SDK v1.75.0](https://github.com/anthropics/anthropic-sdk-go/blob/v1.75.0/messageutil.go)
  accumulator used by Fantasy. Anthropic's Python and TypeScript accumulators
  instead retain the last signature delta; the migrated case explicitly chooses
  fragment support.
- `responses_keepalive_streaming` includes a non-JSON `[DONE]` terminal marker.
  The [OpenAI SDK consumes that marker in its stream layer](https://github.com/openai/openai-python/blob/main/src/openai/_streaming.py)
  before JSON decoding. Goose also handles it before event decoding, and Fantasy
  delegates it to its OpenAI SDK stream. Republic's provider stream configures
  the existing SSE reader to stop at that marker for `chat` and `responses`,
  before their JSON parsers run. Other formats retain ordinary SSE behavior.

The raw inputs and Goose expectations remain intact. Both cases pass without
expected-failure marks or rewritten response bodies. The Responses case checks
keepalive handling, text, ID, model, and token usage after the original terminal
marker; the signature case checks reasoning, usage, and opaque-block replay.

Change expected assertions only when the intended Republic behavior changes,
checking the source case and API contract. There is no generated output baseline
or automatic baseline update. The EOF formatting hook excludes raw SSE inputs
to preserve their event separators.

Both sources use Apache-2.0. Original licenses and applicable notices are retained
as `LICENSE.fantasy`, `NOTICE.fantasy`, and `LICENSE.goose`.


## Anthropic cumulative usage regression

`cases/anthropic_message_delta_fields_streaming/0.sse` preserves the bytes of
`tests/lib/streaming/fixtures/message_delta_fields_response.txt` from
[anthropic-sdk-python@5139cf2](https://github.com/anthropics/anthropic-sdk-python/blob/5139cf2e7d07aa618a6c30b7e0c712f10ccb5ad9/tests/lib/streaming/test_messages.py),
`TestAsyncMessages::test_message_delta_fields_propagated` (Apache-2.0; `LICENSE.anthropic`).
SHA-256: `194442cb0bb34fa71ebfe7779221ed0761f6ca1714e626c01178e81dd3b79600`.
This SDK input is not claimed as a production recording. Cumulative usage includes thinking tokens;
Republic counts cached reads/writes in input tokens and thinking in output tokens. Public usage
event accounting uses the common golden stream check. The existing
`goose_messages_cache_streaming` case covers preservation of omitted counts.


## Chat multi-choice regression

`cases/openai_chat_multi_choice_streaming/0.sse` is the byte-identical SDK fixture used by
[openai-python@59738a2](https://github.com/openai/openai-python/blob/59738a289ee82c7b86bf1e10230cceb6daa9716d/tests/lib/chat/test_completions_streaming.py),
`test_parse_pydantic_model_multiple_choices` (Apache-2.0; `LICENSE.openai`). Its SHA-256 is
`a491adda08c3d4fde95f5b2ee3f60f7f745f1a56d82e62f58031cc2add502380`.
The input carries three interleaved choices; only choice 0 reaches the single-response API.
The case uses the common golden runner and streaming consistency assertions; there is no
second copy of the input in the format tests.


## Additional provider recordings

The `provider_sample_*` cases exercise Z.ai reasoning/usage and reasoning replay, xAI usage,
OpenRouter tool identity and streaming reasoning, and Azure authentication/routing through the
same golden runner and numbered response format. `PROVIDER-SAMPLES.md` pins their Fantasy cassette
sources, transformations and response hashes. Recorded provenance describes the inputs; it does not
make Republic's own request conventions evidence of the recorded service's requirements.


## ReqLLM streaming recordings

[ReqLLM `f8d173f`](https://github.com/agentjido/req_llm/tree/f8d173fdd5007f3b53831f82641e29dac93fd4c6)
(2026-11-30, Apache-2.0; `LICENSE.reqllm`) stores VCR responses in JSON
wrappers. For each body, base64-decode each `chunks[].b64` entry and concatenate
in array order. Do not reserialize SSE or normalize the Gemini CRLF separators.
The paths below are relative to upstream `test/support/fixtures/`; see the
[provenance audit](PROVIDER-SAMPLES.md#recorded-samples-reqllm-vcr-transcripts) for
immutable file links and selection notes.

| Case and body | Source wrapper | Captured (UTC) | Wire model | SHA-256 |
| --- | --- | --- | --- | --- |
| `reqllm_openai_responses_tool/0.sse` | `openai/gpt_6_luna/billing_client_function_streamed_call.json` | 2026-10-09T01:14:57.394791Z | `gpt-6-luna` | `a10bfc9cb7beb09c6fee560adccf6cf665b4cf333a52040b98e50ee2121027dd` |
| `reqllm_openai_responses_tool/1.sse` | `openai/gpt_6_luna/billing_client_function_streamed_result.json` | 2026-10-09T01:14:58.745158Z | `gpt-6-luna` | `dee27c2190900a619a3ba73a726b1d664d3039bd9a766e48e3e7bf48c166788b` |
| `reqllm_anthropic_cache_1h/0.sse` | `anthropic/claude_haiku_4_5_20251001/billing_cache_1h_streamed_cold.json` | 2026-10-09T01:59:07.529200Z | `claude-haiku-4-5-20251001` | `5c2304dc6e1c07be5814a9154aaa509a0572fd37ffad7ec926996f2c1a24cdf7` |
| `reqllm_anthropic_cache_1h/1.sse` | `anthropic/claude_haiku_4_5_20251001/billing_cache_1h_streamed_warm.json` | 2026-10-09T01:59:08.139173Z | `claude-haiku-4-5-20251001` | `ddfdd801148a366d6494e084900cfa32b9abc9cf32c6742e92f398b11bfed62e` |
| `reqllm_gemini_thought_signature/0.sse` | `google/gemini_3_5_flash/streaming.json` | 2026-05-29T22:20:37.184836Z | `gemini-3.5-flash` | `d191a57d1f03b41fead2ab1e9dd7f58017ebfb905ae3c905bbc875c57fbc41fa` |

The OpenAI capture is a paired Responses tool exchange. The two Anthropic
bodies are repeated requests against a cold and warm cache, not conversation
turns. The Gemini stream returns a thought signature on a separate empty text
part, after the visible answer. Republic now keeps ordinary signed text as
provider data for same-format replay, without duplicating the visible text.
A synthetic second reply lets the test check the outgoing history; the Gemini
follow-up is not a second recording. The candidate OpenRouter stream was not
imported because the current Fantasy replay already covers its wire behavior.


## Responses null-item regression

`cases/responses_null_output_items_streaming/0.sse` adapts the synthetic input in
[openai-python@59738a2](https://github.com/openai/openai-python/blob/59738a289ee82c7b86bf1e10230cceb6daa9716d/tests/lib/responses/test_null_output_items.py)
(Apache-2.0; `LICENSE.openai`). Its SHA-256 is
`609c654ee2aa50d590995e15d2515009e868651c02e65c7321d177834ffb8302`.
The upstream construction is serialized as SSE, retaining event order and sequence numbers.
It is not a production recording and does not establish that null items mean keepalives.
The input is replayed through the OpenAI Responses provider. Valid text and calls following
empty output-item events survive. This case does not establish non-streaming or Copilot behavior.


## Responses lifecycle replacements

`cases/responses_lifecycle_replacements/0.sse` serializes the events constructed by
[`openai-python@59738a289ee82c7b86bf1e10230cceb6daa9716d`](https://github.com/openai/openai-python/blob/59738a289ee82c7b86bf1e10230cceb6daa9716d/tests/lib/responses/test_lifecycle_replacements.py),
`test_final_output_keeps_completed_lifecycle_replacements`, with `terminal="null"`,
`duplicate=False` and `tool_id="null"` (Apache-2.0; `LICENSE.openai`). Its SHA-256 is
`f782d678c56e05ae3026c835d2d3bde30e6a110d36aa465cf1512da2a88b1c48`. Serialization uses the upstream `json.dumps` expression, including sequence numbers.

This is an upstream SDK synthetic robustness case, not a production recording. It covers stable
message IDs, sparse item-event indices, reordered/partial lifecycle snapshots, replacement text
and tool arguments, and null terminal output. The final answer and call must contain the latest
replacement once. It does not establish support for changed/absent message IDs or Copilot-specific
combinations. The existing golden runner checks public streamed/final consistency.
