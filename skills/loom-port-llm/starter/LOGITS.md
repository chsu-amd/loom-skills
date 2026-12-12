# Opt-in logits readback

Generated packages sample on the device. This feature lets a host that links `libloom_text_embed` (the Gufo extension) read the
full-vocabulary logits row of chosen spans, to sample on the host (grammars, logprobs, min_p, penalties). Every package carries it;
it is off at load and off per span, and the default stage compiles to the same code with it off (tests/test_logits_fold.py).

## The chat dialect (for host grammars)
A host that samples from the logits applies grammars (`tool_choice` required/named, strict schemas, response formats)
to the model's own tokens, so it needs the model's native tool-call format and reasoning markers: the `chat` object of
`llm_config.json`. `model.json` lists `llm_config.json` as a data file of `program/prepare.loom` so loom-fetch delivers
it with the package (Loom and loom-serve ignore it).

## Switches (both opt-in)
1. **Load-time capability.** Card config key `llm.logits` (bool). Every package declares it `false` in `model.json`
   (`variants.<v>.services.chat.config`, next to `llm.card`): key present = the package supports the readback, so a host can refuse
   a logits load on an older package cleanly. The embed layer rewrites it to `true` for a logits load; to try it from a file, set
   `"llm.logits": true` there in a copy of `model.json`. The card config reaches `prepare.loom` (which gives each stage its
   `llm.logit_slots`), `storage.loom` (the `outputs` allocation grows) and every `@llm_advance` stage (the export launch is
   compiled in). With `false` the allocation and the stages are the default ones.
2. **Per-request key.** `"logits": true` as a top-level key of the request body (control.loom `request_options`). It sets bit 30 of
   the request's sampling record `top_k` (the k bits stay as sent and a later `top_k` key keeps the bit). The device still samples,
   with one difference: the sampler reads the flagged word as a `top_k` above its 64-candidate cap, so an explicit `top_k` below
   64 is sampled as 64 while the bit is set.
   A span without the bit exports nothing. Only spans that select a token (the
   last token of a prompt, every decode step) have a row.

## Where the row is
After an ordinary epoch (undrafted: `loom_serve_text_model_epoch`, no output limits), the `outputs` allocation (state allocation 5)
holds, besides the span tokens in its first bytes:

| field | value |
|---|---|
| region start | byte 32768 (after the 8192 span tokens of 4 B) |
| row of span i | `32768 + i * row_bytes`, i = the span's index in the epoch plan, i < slots |
| slots | `min(span_capacity, rows)`: the allocation holds `32768 + slots * row_bytes` bytes (an epoch's spans are distinct rows; a span with i >= slots exports nothing) |
| row_bytes | `ceil(vocab / 128) * 512` (f32, little endian) |
| valid values | the first `vocab` floats: the logits as the sampler sees them (a logit softcap is applied, argmax unaffected) |
| padding | the rest of the row is `-3e38` |

The embed layer downloads it with the runtime's transfer API (`loom_serve_text_state_allocation(state, 5)` +
`loom_serve_execution_transfer`, the pattern of `loom_text_embed.c` checkpoint images). At T=0 `argmax(row)` is the device-selected
token (ties: lowest index). The device token is still returned through the ordinary feedback; the host feeds its own sampled token
back through the forced-token path.

Allocation size with the capability: `32768 + min(span_capacity, rows) * row_bytes` (slot 5 only; e.g. 4 rows x 151,936 vocab = +2.4 MB). A reader derives `row_bytes = (allocation_bytes - 32768) / slots`.
Drafted packages: advance (undrafted) epochs export; verify, warm and propose stages are untouched.

## Token log probabilities in loom-serve
A loom-serve that knows the `logits_epoch` role answers the OpenAI `logprobs` / `top_logprobs` keys of chat completions from the
same rows, with no embed layer. Build the package with `build.py ... --draft none --logprobs`:

| part | with `--logprobs` |
|---|---|
| card config | `"llm.logits": true` and `"llm.logprobs": true` (a default build: `"llm.logits": false`, no `llm.logprobs` key) |
| request key | `"logprobs": true` sets bit 30 like `"logits": true` (loom-serve passes the whole body to `request_options`), only in a package loaded with `llm.logprobs`; any other package ignores the key as before |
| `prepare` | control state [4, 8) = the slots, `min(span_capacity, rows)`; 0 without `llm.logprobs` |
| `resize_state` | when the slots are not 0, allocation 5 keeps `32768 + slots * row_bytes` bytes (loom-serve accepts no other size after load) |
| `encode_epoch` | control state [0, 4) = the leading spans to read back: up to the last span whose row the export kernel writes (selected, flagged, span index below the slots) |
| `epoch` | when that count is not 0, downloads `32768 + count * row_bytes` bytes of `outputs` into the ordinary feedback buffer (the span tokens, then the rows) |
| `text_logits_epoch_v1` | the role loom-serve calls after `publish_epoch`: one record per span, `{byte offset of its row in that buffer, vocab}`, zeros for a span without a row; it returns the buffer |

loom-serve takes the log-softmax of the row's `vocab` floats on the host: the selected token's `logprob` and up to 20
`top_logprobs`.

| limit | detail |
|---|---|
| undrafted packages | `build.py` refuses `--logprobs` with a drafter (`--draft none`; the default is `auto`) |
| slots are fixed at load | `min(span_capacity, rows)` with the preset's `rows`. loom-serve adds rows when more requests are in flight than the preset has; `resize_state` then keeps the logits region at the load's size, so a span at or above the slots has no row. A response that misses the row of one token answers `"logprobs": null` (a stream sends no further items); 16 asking at once on a 12-row build: 5 of 16 reported. Build with `--rows` >= the concurrent requests that ask |
| `llm.logits` without `llm.logprobs` | the region follows the rows (`min(span_capacity, rows)`), and loom-serve refuses a resize that changes allocation 5 (`source resize changes allocation role 5`, then every request fails): such a load must not grow its rows |
| older loom-serve | one without the `logits_epoch` role loads the package and answers `"logprobs": null` |
| `top_k` | an explicit `top_k` below 64 is sampled as 64 in a request that asks (switch 2) |
| values | the row as exported (table above): after the logit softcap and the request's presence / frequency / repeat penalties (the device writes them into the row before it samples), before temperature, `top_p`, `top_k` and `min_p` |
| transfer | `row_bytes` per reported span and epoch (151,936 vocab: 0.6 MB) |

## Exercise it without Gufo
- Kernel: `make_kernel_tests.py` emits `@logits_export` (bit-exact copy, an unflagged and an unselected span export nothing);
  `run_kernel_tests.sh` runs it with the other kernel tests on a GPU.
- Program: `fleet/build_fleet.py` builds every package's programs offline; `loom-opt llm.loom --pass=canonicalize --pass=cse --pass=dce
  --pass=symbol-dce --config=llm.context=... --config=llm.logits=true|false` shows the stage with and without the export launch.
- Package: set `"llm.logits": true` in the card config, serve with the embed layer, send a request with `"logits": true`, and
  download allocation 5 after the epoch (layout above).
- Proof the default path is untouched: `fleet/stage_equiv.py BASE HEAD --compile` (every package: all command programs and kernels of
  base fold to identical text at head; what head adds is only the export kernel).
- Opt out of the code entirely for a model: registry choice `feature.logits_export` = false (env `LLM_LOGITS=0`).
