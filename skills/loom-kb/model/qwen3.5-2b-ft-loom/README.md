# Model: qwen3.5-2b-ft-loom

Strix Halo choices of a Qwen3.5-2B fine-tune (image and video input) served from its BF16 safetensors, not quantized: prefill
chunk 4096, 256-row prefill GEMMs in groups of 2 output tiles with the f16-output swiglu, the prefill GEMMs' F16 copy
(`prefill.gemm.bf16_f16`), the BF16 image tower with 256-row tiles (`vision.bf16`, `vision.bf16.bm`) and projection window 16
(`vision.window`, served with `--memory_bytes=24000000000`). The evidence of each rule is in scope.json.

The package is not published, so the slug is not in `fleet/manifest.json` (tests/test_scopegaps.py `NOT_FLEET`); a build takes
this node with `build.py --slug qwen3.5-2b-ft-loom`.
