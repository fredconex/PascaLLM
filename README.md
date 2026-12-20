# PascaLLM

GGUF language model inference in Free Pascal, by Alfredo Fernandes. AVX2 on the CPU, optional Vulkan
(any GPU) and CUDA (NVIDIA). No packages needed.

Derived from [qwen3.c](https://github.com/adriancable/qwen3.c) by Adrian Cable. Quantization tables and
block layouts follow [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).

## Models
`qwen2`, `qwen3`, `qwen3moe`, `qwen4exp` (Qwen4-35B-A3B) and `nemochonk` (see [Doc/NEMOCHONK.md](Doc/NEMOCHONK.md)).
Text only. Split files (`-00001-of-0000N.gguf`) work: pass the first one.

Quantizations: F32, F16, BF16, FP8, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4. The IQ and low-bit formats use less memory but generate more slowly.

## Build
Free Pascal 3.2+ and an x86-64 CPU with AVX2.

    build.bat          (Windows, writes pascallm.exe and checks its revision)
    ./build.sh         (Linux)

or open `pascallm.lpi` in Lazarus.

## Run

    pascallm model.gguf                     chat in the console
    pascallm model.gguf -S 8080             OpenAI compatible server on http://127.0.0.1:8080/v1

| Option | |
|---|---|
| `-t` `-p` `-s` | temperature (0.6), top-p (0.95), seed |
| `-c` | context window, default 4096, 0 = model maximum |
| `-l` | maximum new tokens per reply, 0 = no limit |
| `-n` | threads, 0 = automatic |
| `-m generate\|chat`, `-i`, `-y` | mode, input prompt, system prompt |
| `-r 0\|1` | reasoning off / on |
| `-b` | prompt batch size in tokens, default 512 (try up to 4096) |
| `-x 1\|2` | where the time goes, per phase (2 adds Vulkan timestamps) |
| `-w 1` | read the whole model into memory first |
| `-V <MB>` | Vulkan GPU: 0 = off, N = memory margin: the weights may use the device memory minus N MB (`-V 2048` on a 12 GB card uses 10 GB) |
| `-g <MB>` | NVIDIA CUDA GPU, same margin meaning |
| `-E -D -K -F` | GPU experts for prompts, cached experts for decode, GPU keys/values, whole layers (Qwen3/Qwen4) |
| `-S <port>`, `-H <addr>`, `-k <key>` | server port, listen address, API key |

In chat `/reset` starts over and `/exit` quits. `pascallm vkinfo` and `pascallm gpuinfo` describe the GPUs.

## Server
`GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/completions`, streaming included. Fields:
`messages`, `prompt`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream`, `reasoning_effort`,
`chat_template_kwargs`. Requests run one at a time and the conversation is cached, so a client that resends
its history only pays for the new messages. Closing the connection stops the generation. Qwen4 gets tools and
`reasoning_content` from the official template; NemoChonk gets its Mistral layout with reasoning; other
families get ChatML.

## Memory
The model file is memory mapped, so it loads at once and the first reply is slower while the weights are read.
For good speed the weights in use should fit in RAM.

## Source layout
| File | Contents |
|---|---|
| `pascallm.pas` | command line, chat loop |
| `transformer_unit.pas`, `nemochonk_unit.pas` | forward passes |
| `quant_unit.pas`, `iq_tables.inc`, `rowkernels.inc` | quantization formats and AVX2 kernels (`genrows.py` writes `rowkernels.inc`) |
| `tensor_unit.pas`, `threads_unit.pas` | matrix products, thread pool |
| `ggufloader.pas`, `tokenizer_unit.pas`, `sampler_unit.pas`, `server_unit.pas` | GGUF reader, BPE / Tekken tokenizer, sampling, API server |
| `Vulkan/` | Vulkan backend; shaders in `shaders/`, compiled to `vk*.inc` by the `gen*.py` scripts (need `glslangValidator`) |
| `CUDA/` | CUDA backend; kernels (`*.cu`) are embedded with `python CUDA/embed.py` |
| `Test/`, `Tools/` | tests and `gguf_dump.py` |

Switches for experiments are environment variables starting with `QWEN_` (see the source).
