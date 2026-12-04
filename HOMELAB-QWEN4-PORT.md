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

## Concrete QE patch map

The following is the minimum unit boundary for a reviewable port. It is not a
claim that changing tensor names alone produces a working graph.

### `pack.h`

- Introduce a `QE4PK01` header and a versioned model descriptor:
  `embedding_length`, `block_count`, `expert_count`, `expert_used_count`,
  `expert_ffn`, `shared_ffn`, Gated DeltaNet dimensions, full-attention
  dimensions, recurrent-layer mask, HC count/rank, indexer dimensions/top-k,
  QSA compression ratio, PLE layer/ranges/hash constants and MTP presence.
- Keep Qwen3.6's `QE36PK01` reader intact so one installed QE binary cannot
  silently reinterpret an old production pack.
- Remove the assumption that all model inputs are packed. The PLE table stays
  as a separate sidecar/shard indexed by `per_layer_token_embd.weight`.

### `qconv.cpp`

Weights that are shape-compatible after validation:

- 40 × routed `ffn_gate_exps.weight`, `ffn_up_exps.weight` and
  `ffn_down_exps.weight`: convert expert-major with the existing IQ4_NL SoA
  layout after checking `[256, 512, 2048]`.
- router, shared gate and shared expert weights: reuse the existing packing
  kernels after shape checks.
- recurrent Q/K/V, gate, convolution, decay, alpha/beta, norm and output:
  accept either merged `attn_qkv_gate.weight` or the separate QKV/gate
  tensors, then write separate QE4 entries. QE's current Gated DeltaNet output
  gate must be changed from the Qwen3.6 operation to the Qwen4 graph after
  comparison.
- full-attention Q/K/V and output: existing row packing and quantizers are
  candidates, but the attention consumer is replaced.

New pack entries:

- final HC mixer: `output_hc_norm.weight`, `output_hc_down.weight`,
  `output_hc_up.weight`;
- per layer HC:
  `blk.N.hc_attn_norm.weight`, `hc_attn_up.weight`,
  `hc_attn_down_inject.weight` (or down + injection separately) and the same
  five-entry FFN group;
- QSA indexer: `indexer_q_proj`, `indexer_k_proj`, `indexer_q_norm` and
  `indexer_k_norm`;
- PLE module: `ple_key`, `ple_value`, grouped key/query/convolution norms and
  `ple_conv1d`; and
- MTP: existing embed/norm/projection names plus
  `nextn.hc_head_norm`, `nextn.hc_head_down` and
  `nextn.hc_head_up`.

`qconv` must reject missing, duplicate or unexpected rank/shape values before
allocating the expert output blob. The 11.5 GiB PLE tensor is copied by
reference from its shard, not quantized into or uploaded with the QE4 pack.

### `qe.cpp`

Graph and state changes:

1. Replace `X` as the residual with
   `[token, 4, 2048]` HC streams. `build_hc_mix` selects and norm-mixes these
   streams, then `build_hc_combine` adds the block output with a per-stream
   sigmoid-scatter weight. This affects attention, MoE and final output, not
   merely initialization.
2. Keep DeltaNet's recurrent state per slot, but change the output gate and
   verify a checkpoint/rollback against the stock Qwen4 graph.
3. Add a PLE recurrent-cache history for the n-gram input and a host-side hash
   row gather. A gather returns `(ngram_size - 1) * heads_per_ngram` rows per
   token. Gate/value/conv operations then inject into the four-stream residual
   at the metadata-selected layer.
4. Add a QSA index cache:
   - raw 128-wide index key per QSA token;
   - compressed pool key grouped by the model's compression ratio;
   - 4-head index query;
   - top pooled blocks plus the uncapped tail; and
   - selected ordinary K/V pages passed to the attention kernel.
5. Keep QE's ordinary int8 K/V cache, but separate its allocation from the
   index and pool caches. The current single `BT` page table is insufficient
   because cache invalidation and prefix reuse now span three structures.
6. Change MTP hidden state from 2,048 to 8,192 values per slot/position and
   make rollback snapshot both HC residual and recurrent/QSA state. The first
   validation remains depth zero; depths one and two are experiments.

The reusable surface is therefore the SoA quant/dequant code, AVX2/SYCL expert
workers, expert arena and CRF policy—not the current forward loop, attention
cache or MTP code.

### `run-qe.sh` and Kubernetes

- Keep Qwen3.6's production arguments unchanged in `qwen.yaml`.
- A future Qwen4 derivative gets its own pack directory, profile and command;
  it must not consume or write `/models/qe-work`.
- Initial state remains MTP off. The QE4 process should report separate
  counters for PLE page reads, expert hits/misses, QSA index work, accepted
  drafts and verification tokens.
- CPU workers start at 4, with 3 and 5 tested separately.
- Expert residency is budgeted in MiB from an explicit VRAM target after dense
  weights/KV/index/PLE/MTP workspace, not set to a copied expert count.

## Numerical validation ladder

Use the stock `qwen4exp` llama.cpp service as the target reference:

1. PLE hashing: compare row indices for fixed token sequences, including BOS,
   EOS, repeated and image-placeholder token IDs.
2. Each recurrent layer: compare pre-attention mixed input, post-DeltaNet
   output, MoE output and HC residual; first logits may differ while an earlier
   tensor still matches.
3. Each QSA layer: compare index Q/K, compressed pool K, selected block IDs,
   ordinary attention output and HC residual.
4. End-to-end deterministic decode: top-1 token and logit agreement over a
   fixed short corpus, then KL/top-1 over representative text.
5. MTP: compare draft logits and verifier acceptance on the same seed; only
   enable a depth when token equivalence is preserved and end-to-end speed
   improves.

Stop a stage rather than offsetting a later mismatch when any earlier stage
does not match.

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
