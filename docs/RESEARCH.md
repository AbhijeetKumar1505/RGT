# RGT research guide

**Research question** — How far can a small, locally trained Rust transformer progress from matching familiar replies to writing coherent new text?

[Milestones and acceptance criteria](MILESTONES.md) · [Setup and commands](../README.md) · Baseline revision `18dc969` · 13 December 2026

Start with the [baseline replay](#replay-the-baseline) if you want to reproduce the results. For the next training experiment, read [story preparation](#prepare-the-story-pilot) and [writing evaluation](#score-new-writing) together.

## How the experiments fit together

The current chatbot learns from question-and-answer pairs starting with random weights. The proposed experiment adds a stage where the model learns ordinary text first. Comparing two models on the same questions helps isolate the contribution of that stage.

```mermaid
flowchart TD
    S["Training stories"] --> P["Predict the next token throughout each story"]
    P --> B["Pretrained weights and frozen tokenizer"]
    B --> W["Score new story continuations"]
    B --> F["Fine-tune on assistant replies"]
    D["Same training conversations"] --> F
    D --> C["Train from scratch with the same tokenizer"]
    F --> E["Compare answers and story quality"]
    C --> E
    W --> E
```

Use identical model dimensions, token IDs, dialogue splits and decoding settings for both branches. Record the extra training tokens and time spent on pretraining. The existing 32-position chatbot provides a historical reference. The controlled comparison needs a fresh model with the same context length as the story model.

## What the baseline tells us

The saved model learned useful associations. On CPU it answers `who are you` with “I'm RGT, a small chatbot built in Rust.” It also answers the typo `aht is rust` correctly. Capitalizing the question as `What is Rust?` produced a greeting in an earlier trial. That contrast is a reason to keep spelling and capitalization tests separate from clean prompts.

| Observation | Interpretation |
| --- | --- |
| 302 prompts map to 43 distinct replies. | A high score is possible by learning a relatively small set of answer patterns. |
| The 30 held-out prompts have 28 distinct reference replies. All 28 appear in training. | Exact match measures familiar-answer paraphrases. It gives little evidence about unseen facts or original prose. |
| CPU Flex matched 24/30. WGPU Vulkan matched 2/30. | The inference path materially affects the result. The underlying cause is open. |
| During training, the reported training-set evaluation loss was 0.1597 before saving and 0.3428 after reloading. | Compare the same in-memory tensors and device configuration before attributing the difference to serialization. |
| Reported validation loss reached 0.2877 at epoch 10 and 0.3213 at epoch 40. | The best recorded validation checkpoint and final weights differ. The replay below uses the final weights. |

These are observations from one run on an AMD Radeon RX 6500M. The CPU and WGPU scores were replayed on 13 December 2026. The losses come from the original training log. The 30 prompts have already informed development, so future claims about progress need a fresh test set.

## Replay the baseline

Use PowerShell from the project root with the original `checkpoints/chat-v1` files. Check hashes with `Get-FileHash` if a replay differs. Retraining creates a new run. The original binary weights are local and excluded from Git.

| Artifact | SHA-256 of the measured file |
| --- | --- |
| `model.mpk` | `B80C6676AD875BDF23D48B81B790D3C2145655387325AE8FC6369E07ACA5B161` |
| `tokenizer.txt` | `0DCC3EDEE44D5D9CD9A22CCF0B00FCAB51A9FE1D926578C0A5C78D124B800011` |
| `model_config.json` | `20F643EBD92ED329FF41452D17E106A3608D472FDFAED0A146B81B8CB1C0F735` |

Build with `cargo build --locked --release`. The following replay selects every tenth nonempty pair, exactly as the chat loader does. The ordinary `test` command runs eight demonstration prompts. This replay uses `chat` so it can supply all 30 validation questions.

```powershell
$pairs = @(Get-Content -LiteralPath data/chat.txt | Where-Object { $_ -match ' => ' })
$validation = @(for ($i = 9; $i -lt $pairs.Count; $i += 10) { $pairs[$i] })
$questions = @($validation | ForEach-Object { ($_ -split ' => ', 2)[0] })
$expected = @($validation | ForEach-Object { ($_ -split ' => ', 2)[1] })
$output = @($questions + 'exit' | .\target\release\rgt-chatbot.exe chat --checkpoint checkpoints/chat-v1 --cpu --temp 0 --max-tokens 24)
if ($LASTEXITCODE -ne 0) { throw "Chat command failed" }
$actual = @($output | ForEach-Object { if ($_ -match 'Bot > (.*)$') { $Matches[1].Trim() } })
if ($actual.Count -ne $expected.Count) { throw "Unexpected reply count" }
$misses = @(for ($i = 0; $i -lt $expected.Count; $i++) {
    if ($actual[$i] -cne $expected[$i]) { $questions[$i] }
})
"$($actual.Count - $misses.Count)/$($actual.Count) exact matches"
$misses
```

The [replay script](../scripts/check-inference.ps1) defaults to one CPU run, checks the weights hash and writes `target/chat-v1-replay.csv`. It trims surrounding whitespace and compares case and punctuation exactly. It relies on this checkpoint's short context. The chat client reserves 24 of 32 positions for generation, so previous turns fall out of the prompt. Insert `/reset` between questions when evaluating a longer-context model.

**M1 experiment, 14 December 2026.** On the RX 6500M with Vulkan, input IDs and embeddings matched. The first observed discrepancies were in the attention key and value projections. For `who are you`, limiting WGPU to one task per submission reduced the maximum absolute logit difference from about 13.58 to 0.0000095. In one preliminary run with this setting, GPU and CPU generated identical text for all 30 prompts. Each matched 24 references. The [device setup](../src/train.rs) now uses `tasks_max(1)`. This addresses prediction differences in that experiment. Its effect on training throughput and system stability is unknown.

**GPU verification is paused.** Unexpected shutdowns occurred around GPU diagnostics on the development laptop. Keep that machine on CPU until the power issue is investigated. The CLI requires `--gpu` to use WGPU. On a stable system, the replay script's `-IncludeGpu -Runs 3` options select the full M1 comparison. Removing `--cpu` alone keeps inference on CPU.

The six CPU misses were `what are you?`, `what is rgt`, `where are you running`, `how do i run a rust project`, `how can i run tests with cargo` and `what does an embedding do`. For example, the model suggested building a project when asked how to run one. A grammatical response can still fail the task.

## First-token memory use

On 14 December 2026, two one-token GPU chats with the frozen `chat-v1` checkpoint stopped at process memory cutoffs before returning a token. With `CUBECL_AUTOTUNE_LEVEL=minimal`, the last sample was 2,268,405,760 private bytes (2.11 GiB). This measures the Windows process. It does not tell us how much VRAM the model used. For scale, 762,624 FP32 parameters occupy about 2.91 MiB before runtime overhead.

The locked source shows one way a small input can trigger a large allocation.

1. Burn 0.22.1 defaults enable `autotune` in `burn-wgpu`, `burn-cubecl` and `burn-cubecl-fusion`. On a tuning cache miss, operations such as matrix multiplication can benchmark kernels to select an implementation. The `minimal` level still permits bandwidth measurements. See `burn-backend/src/cubecl/autotune.rs` and `burn-cubecl/src/kernel/matmul/tune/bounds.rs`.
2. In CubeCL 0.11.4, `cubecl-std/src/throughput/runners/memory_probe.rs` sizes each buffer for two windows. Each window is capped at the smaller of 512 MiB and half the device's maximum page size. A tiny input can use just a small part of each window.
3. The copy benchmark in `memory_direct.rs` reserves separate input and output buffers. When the device limits allow it, this gives `2 buffers × 2 windows × 512 MiB = 2 GiB`. These are temporary benchmark allocations. The size is consistent with the spike, but the sample alone cannot attribute it to this particular benchmark or establish a cause for any shutdown.

[Cargo.toml](../Cargo.toml) selects Burn features explicitly and omits autotuning for inference and training. This trades runtime kernel selection for more predictable startup. It places no hard limit on other allocations. The single-task WGPU submission setting addresses the separate prediction discrepancy.

Run `.\scripts\check-inference.ps1 -FeaturesOnly` from the project root with the locked dependencies cached. It checks Cargo's resolved features without building the model or opening a GPU device. The GPU replay option also performs this check and rebuilds before replay so an old executable cannot silently reuse the former configuration. Hardware validation remains pending.

The check passed for the revised build and rejected a control manifest with `burn/autotune` enabled. A scan of the old Windows release executable found the kernel names `memory_direct_throughput`, `memory_read_throughput`, `memory_write_throughput` and `compute_direct_throughput`. The rebuilt executable contained none of those names. The CPU replay reproduced all 30 previous replies, including the same six misses. These checks verify the build configuration and CPU behavior. Peak GPU memory and first-token latency remain unmeasured for this build.

### Windows software Vulkan check

The [one-token monitor](../scripts/check-software-vulkan.py) runs the release executable with `chat --software-vulkan`. This requests a CPU device and Vulkan explicitly. The monitor selects Chrome's SwiftShader driver for the child process and checks the adapter banner before submitting `who are you`. This runs Burn's WGPU path on a CPU. It cannot measure Radeon VRAM, power draw or hardware stability.

With 64-bit Python on Windows, the frozen checkpoint, a current release build and Chrome installed under Program Files, run `python -I scripts/check-software-vulkan.py` without elevation. The monitor limits each process to 320 MiB of committed memory and two logical processors. It requires at least 1,344 MiB of available RAM and 2,048 MiB of commit headroom to start. It stops after 120 seconds or if available RAM drops below 1,024 MiB or commit headroom below 1,536 MiB. These limits apply only to the monitored check.

On 14 December 2026 the SwiftShader run reached a peak process commit of 176.3 MiB and timed out before returning the first token. A pass requires the expected token `I'm` and a clean exit. This result is inconclusive. Keep physical GPU verification paused.

## Follow one example through the model

The [loader](../src/data.rs) formats a pair as a sequence with role markers. The [tokenizer](../src/tokenizer.rs) reserves five special IDs, starts with 256 byte values and learns frequent adjacent pairs. A vocabulary of 1,024 leaves room for 763 learned merges. The chat-specific training path inserts boundaries during tokenizer fitting so frequently repeated replies stay compositional. The original BPE work explains why subwords help with rare words. RGT uses bytes as its starting alphabet. [Sennrich, Haddow and Birch, 2016](https://aclanthology.org/P16-1162/)

```text
<|user|>
who are you
<|bot|>
I'm RGT, a small chatbot built in Rust.<|eos|>
```

1. **Encode.** Map the formatted text to IDs. The tokenizer learns only from training examples in `--chat-data` mode. It reuses those merges for validation and chat.
2. **Shift.** At position `i`, the model predicts the token at `i + 1`. For the toy sequence `[A, B, C, EOS]`, inputs are `[A, B, C]` and targets are `[B, C, EOS]`.
3. **Mask.** Causal attention lets each position read itself and earlier positions. The loss mask has a different job. It ignores question targets and padding while scoring reply tokens and the end marker. The model can still read the question.
4. **Predict.** Learned token and position vectors are added. Three pre-normalized transformer blocks mix context using four attention heads and a GELU feed-forward network. A final normalization and linear projection produce one score, or logit, per vocabulary entry.
5. **Learn or generate.** Training compares logits with the known next token and updates parameters with AdamW. During chat, the model appends its own prediction and repeats. A wrong early choice changes the context for every later prediction.

The [model](../src/model.rs) uses Burn's `TransformerEncoder` blocks with an autoregressive mask. That mask gives RGT its left-to-right behavior. The [training loop](../src/train.rs) clips gradient norm at 1.0 and decays the learning rate on a cosine schedule. For the underlying ideas, see [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) and the [assistant-only training objective](https://huggingface.co/docs/trl/sft_trainer).

## Diagnose the backend difference

Changing the dataset cannot explain two different answers from identical saved weights and inputs. Disabling Burn's fusion feature in an earlier comparison reproduced the poor GPU replies. That experiment leaves several possible causes open. Consult [Burn's backend guide](https://burn.dev/books/burn/building-blocks/backend.html) and [model persistence guide](https://burn.dev/books/burn/saving-and-loading.html) alongside the version pinned in [Cargo.lock](../Cargo.lock).

| Compare in order | Hold fixed | What a difference would suggest |
| --- | --- | --- |
| Token IDs, last real token index, position IDs and mask | Prompt bytes, tokenizer, padding length | Formatting, indexing or masking |
| Loaded parameters on the host | File hash, tensor name, shape, dtype | Loading, mapping or layout |
| Embeddings, each block output and final normalization | Identical IDs with dropout disabled | The first divergent layer narrows the operation to isolate |
| Next-token logits, top two token IDs and their margin | Same prefix at every step | A near tie can change the winner even when the numerical difference is small |
| Single example versus the same example in a batch | Same weights and position | Shape, broadcasting or execution-path sensitivity |

Use **teacher forcing** during diagnosis. Feed both backends the same known prefix at each position. Compare maximum absolute error, relative error away from zero and whether either tensor contains non-finite values. First measure repeated runs on one device to estimate ordinary numerical variation. Then compare free-running greedy text. Identical output alone can conceal large differences in the other logits.

## Measure learning

For each scored token, the loss is the negative natural logarithm of the probability assigned to its correct target. Let `N` be the number of scored targets, including end markers and excluding padding and masked prompts.

```text
mean loss  = sum of negative log probabilities / N
perplexity = exp(mean loss)
```

For example, two batches with 2 and 8 scored tokens and mean losses of 1 and 3 give a token-weighted loss of `(2 × 1 + 8 × 3) / 10 = 2.6`. Averaging the two batch means gives 2.0. The updated [evaluation code](../src/train.rs) weights each batch by its scored token count and tests this case.

Keep the tokenizer, split, context policy and target mask fixed when comparing perplexity. If tokenizers change, report negative log-likelihood per byte on the same scored text, with a consistent policy for special tokens. Count each target once when evaluation windows overlap. [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)

## Prepare the story pilot

TinyStories is a synthetic collection of short English stories. Eldan and Li showed that tightly constrained language can support coherent generation in small models. Their experiments motivate a pilot on this laptop. RGT's architecture, sampled data and compute budget differ from theirs, so its performance needs direct measurement. [TinyStories paper](https://arxiv.org/abs/2305.07759) · [Dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)

**A loader change comes first.** The current `--data` path adds custom examples to the built-in conversations, wraps raw paragraphs as responses to `continue`, and truncates long sequences. The `--chat-data` path scores replies only and rejects oversized examples. A story model needs every eligible next token across complete documents. [Current loader](../src/data.rs) · [Causal language modeling guide](https://huggingface.co/docs/transformers/tasks/language_modeling)

1. Pick one release and pin its revision. For the proposed pilot use `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt`. The dataset card lists CDLA-Sharing-1.0. Record the terms, hashes and file names in the data manifest. [Published files](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main)
2. Stream whole stories from the designated splits. Inspect real boundaries, normalize line endings and compute document hashes. Remove duplicate and near-duplicate stories across splits. Preserve the published validation split.
3. Sample 10,000 training and 500 validation stories with a recorded seed. Keep the selected document IDs. Reserve 20 development openings from validation and set aside a separate untouched set for the final comparison.
4. Fit BPE on a bounded training-only sample and freeze the merges. RGT's current tokenizer rescans its segments for each merge. Measure fitting time and memory before expanding the sample.
5. Append EOS to each story. For 128 positions, read 129 IDs, shift inputs and labels by one, then advance by 128. Preserve the tail using padding and an ignored loss mask. If packing multiple stories into a window, explicitly decide whether attention may cross EOS. EOS alone does not block attention.
6. Run a short overfit check on a handful of stories. Inspect the first and last targets, then measure tokens per second and peak memory over the M3 pilot. Estimate training time from the observed throughput.

## Score new writing

Freeze 20 story openings, the model revision, decoding policy and token limit. Generate one continuation per opening with the same settings for each model. Hide model names during scoring. A second set of sampling seeds can test sensitivity later.

| Criterion | 0 points | 1 point |
| --- | --- | --- |
| Readability | Fragments prevent understanding | At least two understandable sentences |
| Continuity | Contradicts or abandons the setup | Preserves the main character and situation |
| Progress | Repeats the opening or loops | Adds a plausible event or consequence |

A continuation passes with 3/3. Report the pass count, each criterion's total and examples of failures. Check generated continuations against training stories for long verbatim matches, excluding the supplied prompt. Review matches before counting them as evidence of new writing. This is a local human rubric inspired by the paper's evaluation dimensions. The proposed 12/20 threshold is a project decision.

## Adapt to dialogue and Rust

| Source | Purpose | Preparation |
| --- | --- | --- |
| [RGT chat pairs](../data/chat.txt) | Regression and paraphrase tests | Freeze the baseline split. Add new capitalization, typo and unseen-intent sets separately. |
| [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Candidate source of multi-turn dialogue | The card lists Apache-2.0. Reconstruct parent-child turns, filter for relevant English examples and keep each tree in one split. [Paper](https://arxiv.org/abs/2304.07327) |
| [The Rust Programming Language](https://github.com/rust-lang/book) | Technical grounding | Pin a revision, retain source and license information, write short questions from selected sections and compile code examples. Hold out whole topics for evaluation. |

Fine-tuning starts from the story checkpoint with its existing token IDs. Changing the meaning of an ID changes what the learned input and output rows represent. Keep the tokenizer fixed for the first comparison. The current `train` command initializes a fresh model, so loading pretrained weights for fine-tuning is a planned M4 change. Measure story quality again after fine-tuning to detect forgotten capabilities.

## Estimate a model before training

RGT currently has separate token embeddings and output weights, learned positions, biased attention and feed-forward projections, two layer norms per block and a final layer norm. With vocabulary `V`, context `T`, layers `L`, width `d` and feed-forward width `f`, the parameter count is

```text
P = (2V + T)d + L(4d² + 2df + 9d + f) + 2d
```

| Configuration | V | T | Layers × heads | d / f | Parameters | FP32 training state |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current chat | 1,024 | 32 | 3 × 4 | 128 / 384 | 762,624 | 11.6 MiB |
| Story pilot | 1,024 | 128 | 3 × 4 | 128 / 384 | 774,912 | 11.8 MiB |
| Intermediate candidate | 2,048 | 128 | 4 × 6 | 192 / 768 | 2,590,848 | 39.5 MiB |
| Larger candidate | 4,096 | 256 | 6 × 8 | 256 / 1,024 | 6,901,760 | 105.3 MiB |

The estimate assigns 16 bytes per parameter for FP32 weights, gradients and two Adam moments. Peak allocation also includes activations, attention, logits, temporary buffers and runtime overhead. A materialized attention score array scales with `batch × heads × T²`. Moving from 32 to 128 positions multiplies that array by 16 at fixed batch and head count. Profile the device before deciding what fits.

The candidate rows illustrate budgets. For a controlled experiment, vary one dimension at a time. Width, head count and feed-forward width currently live in [TrainOptions](../src/train.rs). The CLI exposes sequence length and vocabulary size. Large-model scaling research motivates balancing data and compute, but the appropriate ratio for this small GPU experiment remains empirical. [Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)

## Later experiments and reading

| Change | Mechanism | Comparison worth running |
| --- | --- | --- |
| [RoPE](https://arxiv.org/abs/2104.09864) | Rotate query and key vectors using position | Compare loss by position and continuation quality near the context limit. |
| [RMSNorm](https://arxiv.org/abs/1910.07467) | Normalize by root mean square without subtracting the mean | Track convergence, stability and step time against LayerNorm. |
| [SwiGLU](https://arxiv.org/abs/2002.05202) | Gate one projection with a SiLU-activated projection | Reduce inner width to keep the parameter budget comparable with GELU. |
| [KV cache](https://huggingface.co/docs/transformers/cache_explanation) | Reuse past attention keys and values during decoding | Compare greedy outputs and latency. Rebuild the cache when learned absolute positions shift after a window rollover. |
| [Nucleus sampling](https://arxiv.org/abs/1904.09751) | Sample from a variable-size set covering a target probability mass | Compare repetition and readability under fixed seeds. Retain greedy decoding for backend tests. |
