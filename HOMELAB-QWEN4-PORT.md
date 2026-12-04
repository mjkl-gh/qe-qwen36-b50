# Homelab Qwen4 QE port

Upstream: [tonyieong/qe-qwen36-b50](https://github.com/tonyieong/qe-qwen36-b50)
at `a7d667060fc5053a3b094b1169dca450048dc792`.

## Current status

This fork does not yet claim to run Qwen4. The stock
[llama.cpp](https://github.com/ggml-org/llama.cpp) `qwen4exp` runtime is the
current compatibility baseline for the Kubernetes Qwen4 trial. QE remains in
production for Qwen3.6 on a separate service.

`qconv` now rejects a Qwen4 GGUF rather than failing later on a missing
Qwen3.6 tensor. That is intentional. A Qwen4 pack cannot be produced by
renaming Qwen3.6 tensor entries or reusing the `QE36PK01` graph.

## Architecture delta

The common dimensions do not make the old pack compatible:

| Area | Qwen3.6 QE assumption | Qwen4 requirement | Port decision |
|---|---|---|---|
| Trunk | 40 layers, 30 Gated DeltaNet, 10 full attention | Same 30/10 layout | Preserve the layer scheduler only after metadata checks |
| Dense residual | One 2,048-wide stream | Four hyper-connection streams, low-rank 256 mixer | New graph-wide residual shape and two HC modules per layer |
| MoE | 256 routed + 1 shared, top 8, expert FFN 512 | Same visible layout | Expert data and residency are candidates for reuse after tensor-shape validation |
| Full attention | Dense GQA | Qwen Sparse Attention with a 4-head indexer, 128-wide key, compressed blocks, 512-block/2,048-token budget | New index cache and block selection; QE flash attention is not drop-in |
| PLE/Engram | Absent | 10,000,000 rows, 2/3-grams, used at layer 2; IQ4 table is about 11.5 GiB | Keep `per_layer_token_embd` in a separate lazy-mapped shard. Never allocate it in VRAM |
| Linear attention | Qwen3.6 gated DeltaNet equations and state | Similar state dimensions with Qwen4's `qwen4exp` equations and sigmoid output gate | Revalidate numerically; do not reuse kernel constants blindly |
| MTP | 1 full-attention block with 2,048-wide hidden input | 1 full-attention QSA block with four-stream hidden input and HC output mixer | New pack entries, draft state and rollback |
| Tokenizer/chat | Byte-exact Qwen3.6 C++ renderer | Template and tokens are embedded in the Qwen4 GGUF | Initially use llama.cpp's tokenizer/template path; do not claim QE renderer parity |
| Vision | llama.cpp `libmtmd` CPU path plus Qwen3.6 M-RoPE | Qwen4 vision requires a matching projector and its own PLE/image token handling | Optional and separate; text-only is the first acceptance gate |

## QE lessons and portability

### Candidates to retain

- Per-expert instead of whole-layer residency. The 8 GiB initial Qwen4 cache
  stays below the B50's limits and leaves room for dense weights, sparse/index
  KV, QSA workspace and MTP.
- Decayed routing statistics with a warm start, adaptation and persisted
  placement. Current llama.cpp has combined recency/frequency cache policy but
  no QE profile file, so profile persistence remains a fork patch.
- CPU/GPU overlap and host copies for CPU misses. The shared host currently has
  six vCPUs; start at four and benchmark 3, 4 and 5 only.
- Aligned expert storage, SYCL XMX and batched cold-expert verification.
- Quantized KV, page ownership, prefix reuse and one initial slot.

### Not directly reusable

- `QE36PK01`, `pack.h`, all absolute dimensions and `is_recurrent`.
- `qconv.cpp` expert names and the assumption that the pack contains every
  model tensor.
- The Qwen3.6 forward graph, state snapshots, full-attention kernels and MTP
  pack.
- The 128K paged KV layout: Qwen4 needs recurrent state, regular KV and an
  indexer/pool cache.
- The C++ chat template and M-RoPE code.
- Upstream's 5,000/5,900 resident-expert count and 12-thread setting.

## Homelab runtime limits

- Intel Arc Pro B50, 16 GiB VRAM, PCIe 3.0 x8.
- `talos-worker-0`: 6 shared vCPU and 48 GiB RAM.
- Ceph-backed VM disk; model and PLE I/O must be rate-limited and observed.
- One GPU allocation and one inference slot.
- Initial CPU threads: 4. Trial values: 3 and 5.
- Initial llama.cpp MoE cache: 8 GiB.
- Required VRAM headroom: 1.0-1.5 GiB after model load.
- Initial context: 16 KiB fit floor, 32 KiB server ceiling. Larger contexts are
  a separate prefill/KV trial.
- MTP initial state: disabled.

Stop without starting the derivative if:

1. the model reports an architecture other than `qwen4exp`;
2. `per_layer_token_embd` is not lazy-mapped from the host/PVC;
3. projected or observed free VRAM is below 1 GiB;
4. RSS plus the VM and Kubernetes reserve leaves less than 4 GiB host RAM;
5. a checksum, model load, tokenizer, tool call or deterministic smoke test
   fails; or
6. model I/O produces new control-plane, Ceph or node-health faults.

## Smallest honest implementation sequence

1. Add a metadata-driven model descriptor. Create a `QE4PK01` pack containing
   architecture, dimensions, recurrent-layer mask, PLE ranges, HC values and
   MTP shape. Reject mismatches at load time.
2. Extend `qconv` with Qwen4 tensor names:
   - all HC head/layer norm, down, up and injection matrices;
   - PLE key/value/norm/conv weights while leaving
     `per_layer_token_embd.weight` as a shard-side lazy tensor;
   - sparse indexer Q/K projections and norms;
   - QSA compression metadata; and
   - the MTP HC hidden/output mixer.
3. Replace the single-stream forward residual with four HC streams. Verify
   intermediate logits against the current llama.cpp `qwen4exp` graph one layer
   at a time.
4. Add PLE hash generation and lazy host gathers. Keep the 11.5 GiB table
   outside RAM residency accounting; collect page faults, RSS and latency.
5. Replace full attention with QSA indexer/block pooling and the selected
   2,048-token path. Preserve QE's int8 KV only after K/Q/KV selection
   matches.
6. Port MTP with an 8,192-wide HC hidden state, its own indexer cache and
   rollback. Run depth 0, 1 and 2 on identical prompts; record accepted
   tokens/round, verification time, decode speed and RSS/VRAM.
7. Re-enable XMX, SoA and CPU/GPU overlap only after numerical correctness.
   Benchmark short decode, short/medium prefill and long-context separately.

## Image and source strategy

- Compatibility source: the forked QE repository, with this branch pinned as a
  git submodule in the homelab repository. The gitlink is the source revision;
  do not float an engine binary by rebuilding the same tag.
- Qwen4 trial runtime: the existing floating llama.cpp Intel channel
  `ghcr.io/ggml-org/llama.cpp:server-intel`. The channel already has
  `qwen4exp`, lazy PLE and adaptive MoE-cache support; its `/props`, `/metrics`
  and behavior must be recorded for each trial.
- QE derivative image: not built or selected until a Qwen4 pack can pass the
  converter, intermediate-logit and smoke gates. Its eventual build workflow
  should publish a floating homelab channel and record the built git commit in
  `/props`; do not add an image digest without operator approval.
- Conversion/download: source weights remain checksum-verified GGUF shards.
  A future Qwen4 QE conversion Job must write a new `qwen4-qe/` directory,
  never `qe-work`, and must fail if the input architecture is not `qwen4exp`.

## Acceptance evidence

Do not declare parity from a load or arithmetic response alone. Required:

- GGUF checksums and pack magic/dimensions;
- tokenizer and template render fixtures;
- greedy top-1 or KL comparison against the stock `qwen4exp` runtime;
- deterministic text response, reasoning control and structured tool call;
- PLE lazy-read proof with device allocation and RSS sampling;
- MTP depth 0/1/2 comparison with accepted-token and verification counters;
- short-prompt and long-context prefill/decode results;
- free VRAM above 1 GiB and no observed control-plane or storage regression;
- rollback to the untouched `qwen` service without changing `homelab-qwen`.

Until those gates pass, clients continue to use Qwen3.6 and the stock Qwen4
Deployment stays at replica zero.
