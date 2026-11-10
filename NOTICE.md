# Third-party code, models and data

| Item | Licence | How this project uses it |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp), tag `b12286` (commit `77e2db8c`) | MIT | Fetched and built by `scripts/build.sh`; not copied into this repository. `kernel/gscan.cpp` calls its public ggml API. |
| [state-spaces/mamba](https://github.com/state-spaces/mamba), commit `e9594ce1` | Apache-2.0 | `bench/ref_mamba2.py` holds `selective_state_update_ref`, copied unchanged from `mamba_ssm/ops/triton/selective_state_update.py` (lines 224–285). Copyright (c) 2024, Tri Dao, Albert Gu. The copyright line is kept at the top of the file, and the full licence text is in `LICENSES/Apache-2.0.txt`. |
| [STREAM](https://www.cs.virginia.edu/stream/) 5.10, by John D. McCalpin | STREAM licence | Fetched by `scripts/stream.sh` and checked by SHA-256; not redistributed. Unmodified source; only `STREAM_ARRAY_SIZE` and `NTIMES` are set at compile time, as the source allows. |
| [state-spaces/mamba2-1.3b](https://huggingface.co/state-spaces/mamba2-1.3b), revision `c5b59d00` | Apache-2.0 | Downloaded by `scripts/fetch_models.sh`; not redistributed. |
| [unsloth/Llama-3.2-1B](https://huggingface.co/unsloth/Llama-3.2-1B), revision `9535bd9b` | Llama 3.2 Community License | Downloaded for the shared reference run; not redistributed. |
| [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci) (`wiki.test.raw`) | CC BY-SA 3.0 | Downloaded by `scripts/fetch_data.sh` for perplexity; not redistributed. |
| Disassembly excerpts in `results/env/*.asm.txt` | MIT (llama.cpp); STREAM licence (STREAM); GPL-3.0 with the GCC Runtime Library Exception (libgomp) | Short `objdump` excerpts of compiled third-party code, kept only as evidence: ggml's `SSM_SCAN` (finding F1), STREAM's four kernels and libgomp's spin loops (finding F13). `scripts/disasm.sh` writes the last two. |
