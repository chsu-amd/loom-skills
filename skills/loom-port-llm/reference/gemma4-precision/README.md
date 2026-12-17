# Gemma 4 12B numerical profiles

Use a separate output directory to diagnose differences between a named checkpoint
and an uncached prompt, or to reproduce the projection and attention order of a
specific llama.cpp CPU build. Both profiles run on the GPU. The source package
and fleet defaults stay unchanged.

## Build

Start with the [Gemma 4 example](../gemma4-example/README.md), the text-only
12B IT Q4_K_M GGUF and a kit built with `--draft none --logprobs`.
Use the standard single-target example layout with the GGUF under `parameter/`.
The builder checks the GGUF SHA-256 before using the fixed tensor layouts.
Use Python 3.11 or newer and a runtime with the Gemma 4 named checkpoint
extension and log probability export. Run from this directory.

```sh
python reference.py /path/to/pkg /path/to/replay --mode replay
python reference.py /path/to/pkg /path/to/cpu-order --mode cpu
```

Serve one output's `model.json` at a time with the same device and memory
budget as the input package. Keep the source weights in place. Each output
links to that file and contains its own card, tokenizer, programs and
`llm_config.json`. The `reference_profile` record identifies the mode,
GGUF digest and program digest. Both modes require the example's two source
positions per input token. They enable named checkpoints, disable automatic
prefix caching and enable the per-request log probability interface.

## Choose a profile

- **replay** keeps the example model program. A 32-row prefill limit keeps
  a full prompt and its short suffix below the generated 64-row GEMM switch.
  This can increase first-token latency for long prompts. It targets repeatable
  replay within this GPU implementation.
- **cpu** substitutes a reference advance command while using the kit's packet
  layout, page map, sampling, penalties and score export. Use one active
  sequence, greedy text, thinking off, 4,096 context and 512 prefill. Numerical
  comparisons target llama.cpp b13146 on Windows Zen 4 with 16 threads and a
  four-token final prompt batch. A different split or CPU dispatch can change
  the result. This profile prioritizes agreement over speed.

The reference command quantizes activations per 256 values (Q8_K), preserves
the first signed absolute maximum on a tie and distinguishes Q4_K row groups
and Q6_K tiled accumulation from the decode reduction. It keeps F32 queries,
F16 keys and values, and merges the CPU attention partitions in order using
the absolute query position. The output projection supplies raw scores.
The exporter applies the final soft cap once and retains its penalty encoding.
The sampler takes the top-k path with k=1 for greedy output because there are
no fused-head argmax partials.

## Check the result

Use a fresh session for the uncached control. For the fork, append the same user
turn to the full transcript and supply the named checkpoint. Require zero cached
tokens for the control and a nonzero four-token-aligned hit for the fork.
Compare the complete response, finish reason, token counts, chosen tokens and
their log probabilities. Repeat both paths with new sessions and cover all four
prefix remainders. For CPU comparisons feed the same token IDs after each step
and compare logits before sampling. Keep the CPU reference and batch boundaries
fixed when evaluating perplexity.

This is a diagnostic profile for a pinned text package. It makes no claim about
images, concurrent scheduling, stochastic sampling, speculative decoding, other
quantizations or arbitrary prefix lengths.
