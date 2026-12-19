# RGT · Rust Generative Transformer

RGT is a small chatbot that trains from scratch on a local GPU. It uses Rust, Burn, and WGPU to learn next-token prediction from a built-in set of conversations. After training, you can generate replies from the terminal with the saved model.

See the [milestone plan](docs/MILESTONES.md) for the next experiments and their success criteria. The [research guide](docs/RESEARCH.md) explains how the model works, how to reproduce the CPU and GPU scores, and how to prepare a TinyStories pilot.

## Requirements

- A Rust toolchain with Cargo that can build the Rust 2024 edition project and its locked dependencies
- A WGPU-compatible GPU and working drivers for training or optional GPU inference. Chat works on CPU with a saved checkpoint.

## Chat with a saved model

From the project root, run the following command if you already have `checkpoints/chat-v1`.

```powershell
cargo run --locked --release --jobs 1 -- chat --checkpoint checkpoints/chat-v1 --cpu --temp 0
```

Try `hey`, `who are you`, and `what is rust`. Use lowercase like the training prompts. Type `exit` to quit. At this context length the chat client drops earlier turns before answering the next question.

`chat`, `test` and `debug-check` default to CPU. Running without arguments opens CPU chat with `checkpoints/chat-v1` or `checkpoints/`, or shows help if neither model exists. Training requires explicit `--gpu`. RGT uses a file lock to prevent simultaneous GPU commands sharing the same temporary directory.

**GPU testing is paused on the development laptop.** Unexpected shutdowns occurred around GPU diagnostics. The cause is unresolved. Keep using CPU chat and skip all GPU commands below on an affected machine until its stability has been checked.

RGT disables Burn's GPU autotuning to avoid [large temporary benchmark buffers](docs/RESEARCH.md#first-token-memory-use). After fetching dependencies, you can check the build configuration in PowerShell without launching RGT or initializing a GPU.

```powershell
.\scripts\check-inference.ps1 -FeaturesOnly
```

## Train on short conversations

[data/chat.txt](data/chat.txt) contains 302 original question-and-answer pairs covering greetings, RGT, Rust, GPUs, and transformer basics. Several phrasings share each of 43 answers. This is a small experiment in learning to answer familiar questions phrased in different ways.

Run these commands from the project root. The first build may need to download dependencies.

```sh
cargo run --locked --release -- train --gpu --chat-data data/chat.txt --vocab-size 1024 --seq-len 32 --batch-size 16 --epochs 40 --out checkpoints/chat-v1
cargo run --locked --release -- chat --checkpoint checkpoints/chat-v1 --cpu --temp 0
```

Training uses WGPU. The chat example uses Burn Flex and greedy decoding (`--temp 0`) so you can compare replies across runs. Choose a fresh output directory if you already have a checkpoint to preserve.

`--chat-data` uses only the supplied file. It reserves every tenth example for validation before fitting the tokenizer, giving 272 training prompts and 30 validation prompts. The model sees the whole question and learns to predict the reply and its end marker. The tokenizer learns merges within words so repeated sentences remain sequences of tokens. Keep each `prompt => reply` pair on one line and increase `--seq-len` if an example is too long.

## Train on the built-in dialogues

The default commands use `checkpoints/`. Training again in the same directory replaces the saved model.

```sh
cargo run --locked --release -- train --gpu
cargo run --locked --release -- test
cargo run --locked --release -- chat
```

Training uses the built-in dialogues and writes to `checkpoints/`. The `test` command runs a fixed set of demo prompts. In chat, use `/reset` to clear the conversation or `exit` to quit.

For a one-epoch check of the training and checkpoint workflow, use a separate output directory:

```sh
cargo run --locked --release -- train --gpu --epochs 1 --out checkpoints/smoke
cargo run --locked --release -- test --checkpoint checkpoints/smoke --max-tokens 16
```

The default run uses 100 epochs, a batch size of 24, a 72-token context, a target vocabulary of 384 tokens, and an initial learning rate of 0.002. Flags include `--epochs`, `--batch-size`, `--seq-len`, `--vocab-size`, `--lr`, `--data`, and `--out`. Use a fresh `--out` directory to preserve an earlier run.

The `chat` and `test` commands accept `--checkpoint`, `--temp`, `--top-k`, and `--max-tokens`. Git ignores the generated `checkpoints/` folder. Each run writes `model.mpk` (the final weights), `model_best_val.mpk` (the best weights by measured validation loss), `model_config.json`, and `tokenizer.txt`. Inference loads the final weights by default.

## Add training data

Create a UTF-8 text file with one `prompt => reply` pair per line:

```text
what is RGT => RGT is a small transformer that trains on your local GPU.
what is causal attention => Each token can attend to itself and earlier tokens.
```

Pass the file to `train` to add its examples to the built-in corpus:

```sh
cargo run --locked --release -- train --gpu --data path/to/dialogues.txt --out checkpoints/custom
cargo run --locked --release -- chat --checkpoint checkpoints/custom
```

## Model and source

The default model uses three causal transformer layers, four attention heads, learned token and position embeddings, and a hidden size of 128. It trains with a byte-level BPE tokenizer, next-token cross-entropy, and AdamW. The small built-in corpus makes this a learning project, and replies to unfamiliar prompts can be unreliable.

| File | Role |
| --- | --- |
| `src/main.rs` | CLI, demo prompts, and interactive chat |
| `src/debug.rs` | Checkpoint, masking, batch and backend comparisons |
| `src/train.rs` | GPU setup, training, validation, and checkpoints |
| `src/model.rs` | Causal transformer and autoregressive generation |
| `src/tokenizer.rs` | Byte-level BPE tokenizer |
| `src/data.rs` | Built-in dialogues, custom data loading, and train/validation split |

Run the Rust unit tests with `cargo test --locked`.
