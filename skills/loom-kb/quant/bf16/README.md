# BF16

32 values per block, 64 bytes per block (16.0 bits per weight). Dequant helper: gen_llm.py (@g_bf16_values).
Dense matmuls use f16 WMMA on RDNA3 and RDNA4.
MoE expert decode widens BF16 values to f32 for the dot product. Grouped prefill rounds BF16 weights to f16 for WMMA.
The MoE path has GPU coverage on the Radeon AI PRO R9700 with MiniCPM5-15B-A2.5B, 160 experts and top-16 routing.

Data: `format.json`; `starter/formats.py` stays the code source and a test keeps them equal.
