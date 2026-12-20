# NemoChonk Nano (Mistral 5 Nano)

GGUF architecture `nemochonk` (llama.cpp `src/models/nemochonk.cpp`). PascaLLM detects it by itself.

    pascallm.exe NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf -S 1234 -V 2048 -b 4096 -c 32000 -x 1

`run_nemochonk.bat <model.gguf> [margin MB]` does the same. Use `-V` (Vulkan), not `-g` (CUDA).

## Implementation
* `nemochonk_unit.pas` is the forward pass: three residual streams with static read / write / mix weights;
  recurrent layers (Gated DeltaProduct: conv of 4, L2-normalised q/k, three Householder updates per token,
  output gate, per-head RMS norm); attention layers with one KV head and a lightning indexer that keeps
  the top-k keys; latent MoE (sigmoid router with bias, 512 experts, 10 used, one shared expert, gate-less
  experts with the activation `relu(16 tanh(x/16))^2`); dense feed-forward layers. The MTP block is not used.
* MXFP4 (GGML type 39) is decoded by `quant_unit.pas`.
* `tokenizer_unit.pas` has the Tekken pre-tokenizer (`tekken`, `tekken-num3`).
* Chat layout (checked against the model's template): `<s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]
  [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]..[/INST]answer</s>`. The API server accepts
  `reasoning_effort` (low, high, max) and returns `[THINK]..[/THINK]` as `reasoning_content`. Tools, JSON
  schema and images are not implemented.

## What runs where
* Dense matrices (projections, shared expert, latent projections, router, output) are offloaded one by one
  with `-V` until the device memory minus the margin is used (`-V 2048` leaves 2 GB free).
* Routed experts: chunks of at least 128 prompt tokens (`QWEN_NC_GPU_MIN`) run them on the GPU. The experts a
  chunk needs are copied from RAM in double-buffered batches of 128 MB; `Vulkan/shaders/ncexp.comp` decodes
  them from the GGUF bytes (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ2_S, MXFP4) and does
  up, activation, down and the weighted sum in float. About 500 MB of device memory are used.
  Single-token decode and small chunks run the experts on the CPU.
* `QWEN_NC_GPU=0` turns the GPU experts off. `QWEN_NC_TRACE=1` prints the stream magnitudes per layer.
* After editing the shader run `python3 Vulkan/gennc.py` (needs `glslangValidator`).

## Tests
* `Test/vkncgpu.pas` compares the GPU experts with the CPU decoders for every type (about 1e-7 relative error,
  also run on a software Vulkan device).
* `Test/nemochonk/` has a generator for a tiny random `nemochonk` GGUF (`gen_tiny.py`), a float64 numpy
  transcription of the llama.cpp graph (`ref_nc.py`), a test program (`nctest.pas`, set `NC_VK=1` to use the
  GPU experts) and a tokenizer test against the real regular expressions (`gen_vocab.py`, `tktest.pas`).
  With F32 weights the logits match the reference to 1e-6.
* `Tools/gguf_dump.py <model.gguf>` prints metadata, special tokens, chat template and tensors.
