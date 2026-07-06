# Tree Attention (EAGLE) — Progress Notes

## Task

Assignment: "tree attention需要在sglang推理框架里面实现" — implement tree attention
(the EAGLE-style speculative-decoding verify-step attention mask) in the SGLang
inference framework. No specific backend was named in the assignment.

## What "tree attention" means here

EAGLE speculative decoding proposes a *tree* of candidate draft continuations
instead of a single chain. The target model verifies the whole tree in one
forward pass using a custom attention mask shaped by tree topology (a token
attends to its ancestors in the tree, not a flat causal prefix).

Key existing pieces (do not reimplement):
- Tree construction + the flat mask tensor: `python/sglang/srt/speculative/eagle_utils.py`,
  `python/sglang/srt/speculative/triton_ops/spec_tree.py`
  (`sgl_build_tree_kernel_efficient_triton`, `verify_tree_greedy_kernel_triton`),
  CUDA kernel at `sgl-kernel/csrc/speculative/eagle_utils.cu`.
- Orchestration (draft → build tree → verify): `python/sglang/srt/speculative/eagle_worker_v2.py`.
- The mask itself is `EagleVerifyInput.custom_mask` (flat bool tensor) and
  `.positions`, defined in `python/sglang/srt/speculative/eagle_info.py`.
- Per-backend plug points on `AttentionBackend`
  (`python/sglang/srt/layers/attention/base_attn_backend.py:143-158`):
  `get_verify_buffers_to_fill_after_draft()` and
  `update_verify_buffers_to_fill_after_draft()` — let the tree mask/position
  buffers refresh after the draft step, including inside a captured CUDA graph.

## Backend support status (as of this survey)

- **Full hook-based tree-mask support**: `triton_backend.py`, `aiter_backend.py`,
  `trtllm_mha_backend.py`, `trtllm_mla_backend.py`.
- **Handle `is_target_verify()` but not via the hooks** (older/inline path,
  worth checking if they need migrating): `flashattention_backend.py`,
  `flashinfer_backend.py`, `flashmla_backend.py`.
- **No verify/tree support at all**: `torch_native_backend.py`, `nsa_backend.py`,
  and others (`wave_backend.py`, `intel_amx_backend.py`, `xpu_backend.py`, ...).

## Planned target: `torch_native_backend.py`

Chosen because it's SGLang's plain-PyTorch reference attention backend (no
Triton/CUDA kernels) and currently has **zero** verify/tree handling —
`forward_extend` / `_run_sdpa_forward_extend` always assume a flat causal mask
(see `torch_native_backend.py:308,148`). This makes it the cleanest place to add
tree attention from scratch: build a boolean mask and pass it straight to
`torch.nn.functional.scaled_dot_product_attention`'s `attn_mask=` — no custom
kernel work required.

Planned implementation steps (not yet started):
1. In `forward_extend`, detect verify mode (`forward_batch.forward_mode.is_target_verify()`)
   and pull `forward_batch.spec_info.custom_mask` / `.positions`.
2. Add a `_run_sdpa_forward_verify` method (sibling to `_run_sdpa_forward_extend`)
   that, per request, slices the flat `custom_mask` into a `[q_len, kv_len]` bool
   tile (`q_len` = num draft tokens for that request, `kv_len` = that request's
   `seq_lens`), and passes it as `attn_mask=` with `is_causal=False`.
3. Wire `forward_extend` to branch to the verify path instead of the normal
   extend path when in target-verify mode.
4. Use `triton_backend.py`'s verify branch (~line 762-912) as the reference for
   correctness (mask_indptr/qo_indptr slicing logic).

**Naming convention**: this repo has a required skill for anything touching
`srt/speculative/` or related attention backends — `.claude/skills/speculative-naming/SKILL.md`
(verb form `accept_*`/`correct_*`, `bonus_token`, `num_`/`_ct`/`_rate` prefixes,
etc.). Read it before adding any new identifiers here.

## Environment setup (done)

This instance's GPU driver only supports up to **CUDA 12.6** (H100, driver
560.35.03). A plain `pip install -e "python[dev]"` resolved several packages to
CUDA-13 builds by default, each of which crashed at a different point in server
startup. Fixed in this order:

1. **Rust + protoc missing** — sglang now has a Rust/gRPC component
   (`rust/sglang-grpc`) that needs `cargo` and `protoc` to build.
   Installed via `rustup` (`~/.cargo`) and `apt-get install protobuf-compiler`.
2. **torch resolved to a cu13 build** — reinstalled explicitly:
   `torch==2.11.0+cu126` / `torchvision==0.26.0+cu126` / `torchaudio==2.11.0+cu126`
   from `https://download.pytorch.org/whl/cu126`.
3. **`sgl-deep-gemm` (cu13-only)** — irrelevant for a small dense model
   (no MoE/fp8 usage); its import is only caught for `ImportError`, not the
   `RuntimeError` it throws when its cu13 `.so` can't load. Uninstalled
   (`pip uninstall sgl-deep-gemm`) rather than patched.
4. **`sglang-kernel` was cu13-linked** — reinstalled the matching version's
   `+cu129` wheel directly from `https://github.com/sgl-project/whl/releases/`
   (cu12.x wheels are minor-version compatible with a 12.6+ driver, so cu129
   works fine here).
5. **`flashinfer`'s CUTLASS-DSL JIT path** — even plain `rmsnorm` goes through
   `flashinfer.norm` → CUTLASS-DSL JIT, which pulled in cu13
   `nvidia-cutlass-dsl-libs`. Note: `flashinfer` itself is a **hard, unconditional
   import** in `sglang/srt/layers/sampler.py` — uninstalling it entirely breaks
   startup regardless of `--sampling-backend`. The actual fix was swapping only
   `nvidia-cutlass-dsl-libs-cu13` → `nvidia-cutlass-dsl-libs-cu12`, verified by
   calling `flashinfer.norm.rmsnorm(...)` directly in isolation before
   re-testing the full server (much faster than full restart cycles).

`${WORKSPACE}/.env` does **not** currently need any CUDA-related overrides —
the final working state uses the cu126/cu129/cu12-cutlass-dsl combination above
with no `LD_LIBRARY_PATH` hacks.

No HF token is configured on this instance, so the smoke-test model was the
ungated `Qwen/Qwen2.5-0.5B-Instruct`.

## Current state

- SGLang installed editable (`pip install -e "python[dev]"`) from this checkout
  (`main`, commit `602c8615a1`).
- Server verified working end-to-end:
  ```
  source /venv/main/bin/activate
  python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 30000
  ```
  `curl http://127.0.0.1:30000/generate -H "Content-Type: application/json" -d '{"text": "...", "sampling_params": {...}}'`
  → 200 OK, tokens generated. `/health` → 200 OK.
- Server log: `/workspace/sglang_server.log`.

## Next steps

1. Implement the 4-step plan above in `torch_native_backend.py`.
2. Get an EAGLE draft+target model pair for real testing (not yet chosen —
   draft checkpoints are model-specific, e.g. Yuhui Li's EAGLE checkpoints pair
   with specific Llama/Vicuna targets). Launch with
   `--speculative-algorithm EAGLE` (or `EAGLE3`) plus the matching
   `--speculative-draft-model-path`, `--speculative-num-steps`,
   `--speculative-eagle-topk`, `--speculative-num-draft-tokens` flags.
3. Test with `--attention-backend torch_native` once implemented, verifying
   output parity against a known-good backend (e.g. `triton`) on the same
   prompts, plus checking `test/registered/spec/eagle/` and
   `test/registered/spec/utils/test_build_eagle_tree.py` for existing test
   patterns to extend.
