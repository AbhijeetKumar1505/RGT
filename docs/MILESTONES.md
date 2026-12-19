# RGT milestones

**Goal** — Train a small language model locally in Rust that can continue an unfamiliar piece of text coherently, then adapt it to answer short questions. Keep each improvement measurable on the Radeon RX 6500M.

**Baseline** — [Project overview](../README.md) · [Research and experiment guide](RESEARCH.md) · Code revision `18dc969` · 13 December 2026

## Roadmap

| Milestone | Status | Decision at the end |
| --- | --- | --- |
| M0 · Short-answer baseline | Complete | Which result can we reproduce today? |
| M1 · Inference and evaluation | **GPU checks paused** | Can we trust GPU predictions and the reported loss? |
| M2 · Resumable training | Planned | Can a long run survive interruption? |
| M3 · Story pretraining | Planned | Can the small model write a new continuation? |
| M4 · Conversation and Rust | Planned | Does fine-tuning improve answers without losing fluency? |
| M5 · Scaling and speed | Experimental | Which changes earn their memory and compute cost? |
| M6 · Local application | Planned | Can someone else run and inspect the model? |

M1 and M2 prepare the project for longer training runs. Data preparation for M3 can start immediately. M5 is optional. M6 can use the best verified checkpoint from M4. The numerical targets below are proposed project criteria. Record any revisions before running the comparison.

## M0 · Short-answer baseline

The [chat dataset](../data/chat.txt) has 302 prompts and 43 distinct replies. Training used 272 prompts, with every tenth pair held out. All 30 validation prompts have an expected answer that also occurs in training. The score measures how well RGT associates a different wording with a familiar answer.

| Recorded run | Value |
| --- | --- |
| Checkpoint | `checkpoints/chat-v1/model.mpk`, final epoch |
| Training device | AMD Radeon RX 6500M, Vulkan through Burn WGPU |
| Model | 762,624 parameters, 3 layers, 4 heads, 128 hidden units |
| Tokenizer and context | 1,024 tokens in the vocabulary, 32 positions |
| Training | 40 epochs, batch size 16, 680 optimizer updates |
| CPU chat | 24 of 30 exact matches with greedy decoding |
| WGPU chat | 2 of 30 exact matches with the same checkpoint and prompts |
| Known limitation | GPU output differs with the same weights. Short context effectively limits this model to one turn. |

Run the current model from the repository root in PowerShell. A fresh clone needs the [training step](../README.md#train-on-short-conversations) because Git excludes local checkpoints.

```powershell
cargo test --locked --release
cargo run --locked --release -- chat --checkpoint checkpoints/chat-v1 --cpu --temp 0
```

Keep the existing `chat-v1` directory as a reference. Choose a fresh `--out` directory for each experiment. Rebuilding from source and retraining can produce different weights.

## M1 · Inference and evaluation

**14 December 2026** — The first observed differences on `who are you` were in attention key and value projections. With one WGPU task per submission, a preliminary replay matched all 30 CPU replies and scored 24/30 against the references. The original WGPU score was 2/30. See the [experiment notes](RESEARCH.md#replay-the-baseline).

GPU diagnostics coincided with unexpected shutdowns. The cause remains unresolved. CPU is now the default. Keep GPU work paused on the affected laptop pending a stability check.

- [x] Replay the frozen 30 prompts once on both backends and save replies.
- [x] Extend [debug-check](../src/debug.rs) to accept a checkpoint and dataset and test causal masking with two different suffixes.
- [x] Report token-weighted validation loss, perplexity and the number of scored targets. Cover unequal batch lengths in a unit test.
- [x] Disable GPU autotuning and [check the resolved dependency features](RESEARCH.md#first-token-memory-use) without starting a GPU workload.
- [ ] On stable hardware, compare first-token memory use with the previous observations. Record process private bytes and dedicated GPU memory separately.
- [ ] Complete the GPU comparison of IDs, positions, embeddings, each block and logits, including single, batched and reloaded predictions.
- [ ] Verify three independent starts per backend with the final binary using the [replay script](../scripts/check-inference.ps1).

**Done when** three cold starts give the same greedy output per backend, the backends agree on all 30 replies, and CPU exact match stays at least 24/30 for the frozen weights. Record the largest logit difference and the first differing layer for any failure. Verify token-weighted loss against a hand-calculated example with different reply lengths. Keep CPU as the reference until these checks pass.

**Evidence** — A comparison table with backend, driver, batch size, checkpoint hash, first differing token and score. [CLI](../src/main.rs) · [Model](../src/model.rs) · [Loss](../src/train.rs)

## M2 · Resumable training

The current saved weights are sufficient for inference. Continuing the same optimization run requires additional state.

- [ ] Save a versioned training snapshot with weights, AdamW moments, scheduler position, global step, epoch, batch cursor, shuffle order and recoverable random state. Include dataset, tokenizer and model fingerprints.
- [ ] Write a new snapshot completely before marking it current. Keep the previous complete snapshot available if the process stops during a write.
- [ ] Separate resuming an interrupted run from initializing a new task with pretrained weights. Reject a mismatched vocabulary or architecture with an actionable error.
- [ ] Log learning rate, scored tokens, validation loss, elapsed time, tokens per second and peak device memory. Separate startup and shader compilation from steady-state speed.

**Done when** a deterministic 100-step control and a 50-step run resumed for another 50 steps consume identical examples at identical learning rates. Compare their final loss and logits using a tolerance established from repeated uninterrupted controls. An interrupted save must leave a loadable snapshot. Verify that the current `chat-v1` checkpoint still opens.

**Evidence** — A restart test, its two loss traces and a short example of the implemented resume command. [Training loop](../src/train.rs)

## M3 · Story pretraining

**Question** — Can RGT learn to continue a story beyond a familiar question-and-answer pattern?

- [ ] Start with a reproducible sample of 10,000 TinyStories training stories and 500 validation stories. Record the source revision, sampling seed, document IDs, hashes and duplicate counts. Use the [data preparation protocol](RESEARCH.md#prepare-the-story-pilot).
- [ ] Implement a streaming plain-text loader, an all-token training objective and a raw text completion command. Use a single frozen tokenizer across train and validation. Count tokens discarded at boundaries.
- [ ] Keep the current three-layer network. Try 128 positions, a 1,024-token vocabulary and a microbatch of 4. Measure memory and throughput over 100 updates before choosing a longer token budget.
- [ ] Compare against a unigram predictor fitted on training tokens. Freeze 20 openings before training and grade continuations with the [same rubric](RESEARCH.md#score-new-writing).

**Done when** validation loss beats the unigram baseline on the same tokens and at least 12 of 20 continuations pass the rubric. Record training-text matches and failures alongside successes. If the model falls short, inspect tokenization, truncated examples and loss curves before adding layers.

**Evidence** — Dataset manifest, token counts, a loss curve, the 20 scored completions and a loadable checkpoint. [Data loader](../src/data.rs) · [Tokenizer](../src/tokenizer.rs)

## M4 · Conversation and Rust

- [ ] Load the M3 weights and vocabulary. Start a fresh optimizer for supervised fine-tuning. Retain the reserved user, bot and end-of-turn tokens.
- [ ] Curate short dialogue branches and verified Rust questions. Keep an entire conversation tree or related question family in a single split.
- [ ] Score assistant tokens and turn endings. Preserve complete recent turns within the context budget. Include a test where a follow-up requires an earlier answer.
- [ ] Compare the pretrained and adapted checkpoints on 20 new questions, 10 follow-ups and the same 20 story openings. Score the original 30 paraphrases separately.

**Done when** the adapted model improves the new-question score over the pretrained control, answers at least 7 of 10 context-dependent follow-ups correctly, and loses at most two passing story continuations. Verify any runnable Rust examples with the compiler.

**Evidence** — Side-by-side answers with a correctness key, follow-up results and an account of lost capabilities. [Chat history](../src/main.rs) · [Training examples](../src/data.rs)

## M5 · Scaling and speed

- [ ] Profile the [candidate sizes](RESEARCH.md#estimate-a-model-before-training) in ascending order. First vary width or depth with a fixed tokenizer and context. Report the largest stable microbatch for each model.
- [ ] Compare promising models at the same training-token budget, then at the same wall-clock budget. Keep the evaluation prompts fixed.
- [ ] Trial RoPE, RMSNorm and SwiGLU individually. Test KV caching independently of changes to model quality. Evaluate top-p sampling and repetition controls with fixed seeds.

**Done when** each experiment has a documented keep or reject decision. Adopt a larger model only if it fits the measured device budget and improves held-out writing or answer quality. Adopt a cache only if it preserves greedy output across the context boundary and improves measured decoding speed.

**Evidence** — A table of parameters, peak memory, training throughput, first-token latency, decoding speed and quality. Retaining the smaller model is a valid outcome.

## M6 · Local application

- [ ] Stream generated tokens in the CLI and support cancellation. Expose the active model, backend and context limit.
- [ ] Add a local HTTP service and a chat interface with reset, conversation history and visible generation settings.
- [ ] Display training and validation curves from M2 logs. Document setup from a fresh checkout, checkpoint selection and common errors.

**Done when** a new user can start the service from the README, send two related messages, cancel a response, clear the conversation and reload a checkpoint. Confirm the CLI and service agree on the same greedy prompt.

**Evidence** — A short walkthrough and a reproducible end-to-end check.

## Experiment record

Copy this table into the run notes before changing a model or dataset. Keep large weights and raw corpora outside Git.

| Field | Record |
| --- | --- |
| Identity | Run ID, date, Git revision, parent checkpoint and hash |
| Question | Hypothesis, one change, control and success threshold |
| Inputs | Dataset revision, split IDs, tokenizer hash, token budget and seeds |
| Execution | Exact command, backend, driver, model dimensions, optimizer and schedule |
| Results | Scored tokens, loss, task scores, peak memory, throughput and sample failures |
| Decision | Keep, revise or reject, with the next experiment and evidence location |
