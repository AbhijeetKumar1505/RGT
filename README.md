# RGT · Rust Generative Transformer

RGT is a small chatbot that trains from scratch on a local GPU. It uses Rust, Burn, and WGPU to learn next-token prediction from a built-in set of conversations. After training, you can generate replies from the terminal with the saved model.

## Requirements

- A Rust toolchain with Cargo that can build the Rust 2024 edition project and its locked dependencies
- A WGPU-compatible GPU and working drivers. The program prints the selected adapter and backend at startup.

## Train and chat

Run these commands from the project root. The first run builds the release binary and may need to download dependencies.

```sh
cargo run --locked --release -- train
cargo run --locked --release -- test
cargo run --locked --release -- chat
```

Training uses the built-in dialogues and writes to `checkpoints/`. The `test` command runs a fixed set of demo prompts. In chat, use `/reset` to clear the conversation or `exit` to quit.

For a one-epoch check of the training and checkpoint workflow, use a separate output directory:

```sh
cargo run --locked --release -- train --epochs 1 --out checkpoints/smoke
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
cargo run --locked --release -- train --data path/to/dialogues.txt --out checkpoints/custom
cargo run --locked --release -- chat --checkpoint checkpoints/custom
```

## Model and source

The default model uses three causal transformer layers, four attention heads, learned token and position embeddings, and a hidden size of 128. It trains with a byte-level BPE tokenizer, next-token cross-entropy, and AdamW. The small built-in corpus makes this a learning project, and replies to unfamiliar prompts can be unreliable.

| File | Role |
| --- | --- |
| `src/main.rs` | CLI, demo prompts, and interactive chat |
| `src/train.rs` | GPU setup, training, validation, and checkpoints |
| `src/model.rs` | Causal transformer and autoregressive generation |
| `src/tokenizer.rs` | Byte-level BPE tokenizer |
| `src/data.rs` | Built-in dialogues, custom data loading, and train/validation split |

Run the Rust unit tests with `cargo test --locked`.
