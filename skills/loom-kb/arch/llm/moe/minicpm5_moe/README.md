# Family: minicpm5_moe

Use the text starter for MiniCPM5-15B-A2.5B Q4_K_M. The 2048-wide router selects 16 of 160 experts by the biased sigmoid score and normalizes the selected unbiased weights. The selection bias has a large common offset. Check the cutoff margin on the unit sigmoid scale and exclude ordered winners that can tie at f32 precision.

Keep the quoted function and parameter tags in decoded text. The MiniCPM controller converts complete tool calls to the runtime XML grammar and renders prior calls in the checkpoint's own syntax. Select thinking mode explicitly when comparing a rendered request against the template.

## Reproduce the R9700 text package

Set `LOOM_ROOT` to the Linux SDK installation and `WORK` to an empty model work directory. Use `tokenizers==0.22.2` in the benchmark tools environment for this recipe. The 1.0.0 Python class lacks the `Tokenizer.encode` method used by `bench_common.Package.ids`. The port reads the tokenizer and template from the model sources.

```bash
MINICPM5_R9700=1 SPEC=off VISION=0 PREFILL_CAPACITY=4096 CONTEXT_LENGTH=4096 STOP_AFTER=build \
  bash skills/loom-port-llm/port.sh \
  openbmb/MiniCPM5-15B-A2.5B-GGUF:MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  "$WORK" 18552 32 minicpm5-15b
```

Serve `$WORK/pkg/model.json` with the memory budget printed by the build. Use the same GGUF for the llama.cpp reference in the full `loom-benchmark` gates. This recipe uses a 4096-token context and a 4096-token prefill limit. Large prompts fill more expert tiles in one epoch.

`MINICPM5_R9700=1` opts into the RDNA4 down-projection store guard for this checkpoint. Empty 16-row waves still reach the workgroup barriers. They skip writing output rows that no routed token can read. Leave the variable unset to retain the original stores. To reproduce the smaller workspace configuration, also set `PREFILL_CAPACITY=256`.
