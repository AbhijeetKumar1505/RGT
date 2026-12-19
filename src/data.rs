use std::fs;
use std::io;
use std::path::Path;

use crate::tokenizer::{BOT_ID, BOT_TOKEN, BpeTokenizer, EOS_TOKEN, PAD_ID, USER_TOKEN};

/// A single conversational training/validation example formatted as `<|user|>\n...\n<|bot|>\n...<|eos|>`.
pub fn format_turn(user: &str, bot: &str) -> String {
    format!(
        "{USER_TOKEN}\n{}\n{BOT_TOKEN}\n{}{EOS_TOKEN}",
        user.trim(),
        bot.trim()
    )
}

/// Built-in conversational corpus covering greetings, Rust/GPU topics, coding concepts,
/// math/logic, multi-turn follow-ups, and general assistant replies.
pub fn builtin_dialogues() -> Vec<String> {
    let pairs: &[(&str, &str)] = &[
        // Greetings & polite exchanges
        ("hi", "Hello! How can I help you today?"),
        ("hi there", "Hi! Nice to chat with you. What are we working on?"),
        ("hello", "Hello! I am RGT, a small generative transformer running in Rust on your GPU."),
        ("hey", "Hey! Ask me about Rust, transformers, GPUs, or anything you like."),
        ("good morning", "Good morning! Hope your day is off to a great start."),
        ("good evening", "Good evening! What would you like to talk about?"),
        ("how are you", "Doing great and running smoothly on local GPU compute! How are you?"),
        ("how are you doing", "I am doing well, thanks for asking. Ready to help!"),
        ("thanks", "You are welcome! Let me know if you need anything else."),
        ("thank you", "Happy to help! Feel free to ask another question."),
        ("bye", "Goodbye! Have a wonderful day."),
        ("see you later", "See you later! Happy coding."),
        ("ok", "Sounds good. What should we explore next?"),
        ("cool", "Glad you think so! Want to try another prompt?"),

        // Identity & architecture
        ("who are you", "I am RGT, a compact decoder-only transformer chatbot written in Rust using Burn and WGPU."),
        ("what is your name", "My name is RGT, short for Rust Generative Transformer."),
        ("what are you", "I am a local generative language model trained from scratch on your machine."),
        ("what can you do", "I can chat with you, answer questions about Rust and AI, tell jokes, and generate text locally."),
        ("are you running on a gpu", "Yes! I train and generate tokens on your local GPU via Burn and WGPU compute shaders."),
        ("do you run on amd gpu", "Yes! WGPU compiles compute shaders to Vulkan or DirectX 12, so AMD GPUs work out of the box."),
        ("do you need the internet", "No, once compiled and trained, I run 100% offline on your local hardware."),
        ("how were you trained", "I was trained with next-token cross-entropy loss, AdamW, and causal self-attention on your GPU."),

        // Rust programming
        ("what is rust", "Rust is a systems programming language focused on memory safety, concurrency, and C-like speed."),
        ("why use rust", "Rust prevents data races and memory bugs at compile time without needing a garbage collector."),
        ("what is cargo", "Cargo is Rust's package manager and build tool for managing crates, builds, and tests."),
        ("what is ownership in rust", "Ownership means every value in Rust has one owner, and it is dropped when that owner goes out of scope."),
        ("what is the borrow checker", "The borrow checker enforces aliasing rules at compile time so references never dangle or race."),
        ("what is a crate", "A crate is a Rust compilation unit, either a binary program or a reusable library."),
        ("what is a trait in rust", "A trait defines shared behavior that types can implement, similar to interfaces in other languages."),
        ("what is an enum in rust", "A Rust enum is a tagged union that can hold different variants and data, great for pattern matching."),
        ("what is option in rust", "Option represents an optional value: either Some(value) or None, replacing null pointers safely."),
        ("what is result in rust", "Result represents either success with Ok(value) or failure with Err(error) for explicit error handling."),
        ("how do you make a variable mutable", "Use the mut keyword, like let mut count = 0;."),
        ("what is cargo run --release", "It compiles your Rust project with full optimizations and runs the resulting fast binary."),

        // Transformers & Deep Learning
        ("what is a transformer", "A transformer is a neural network architecture that uses self-attention to process sequences in parallel."),
        ("how do transformers work", "Transformers embed tokens, add positional information, and stack self-attention and feed-forward layers."),
        ("what is self attention", "Self-attention lets each token weigh and gather relevant context from earlier tokens in the sequence."),
        ("what is causal masking", "Causal masking blocks attention to future tokens so the model predicts one token at a time left-to-right."),
        ("what is a token", "A token is a subword or byte chunk produced by the tokenizer before feeding integers to the model."),
        ("what is bpe", "Byte-Pair Encoding iteratively merges frequent pairs of bytes or symbols to build a compact vocabulary."),
        ("what is embedding", "An embedding maps discrete token IDs into dense floating-point vectors the network can learn from."),
        ("what is layer norm", "Layer normalization stabilizes training by normalizing activations across features inside each layer."),
        ("what is cross entropy loss", "Cross-entropy loss measures how well the predicted probability distribution matches the true next token."),
        ("what is backpropagation", "Backpropagation applies the chain rule backward through the graph to compute parameter gradients."),
        ("what is adamw", "AdamW is an adaptive gradient optimizer with decoupled weight decay for steady transformer training."),
        ("what is temperature", "Temperature scales logits before softmax: lower values are focused and higher values are more creative."),
        ("what is top k sampling", "Top-k sampling restricts random token selection to the k most probable next tokens."),
        ("what is wgpu", "WGPU is a cross-platform Rust graphics and compute API targeting Vulkan, DirectX 12, Metal, and WebGPU."),
        ("what is burn", "Burn is a pure-Rust deep learning framework supporting WGPU compute shaders and automatic differentiation."),

        // Coding, math & logic
        ("what is recursion", "Recursion is when a function calls itself on a smaller subproblem until reaching a base case."),
        ("what is a hash map", "A hash map stores key-value pairs and uses a hash function for fast average O(1) lookups."),
        ("what is big o notation", "Big O notation describes how an algorithm's runtime or memory grows as input size increases."),
        ("what is binary search", "Binary search finds a target in a sorted list in O(log n) time by halving the search range."),
        ("what is git", "Git is a distributed version control system for tracking source code history and collaborating."),
        ("what is an api", "An API is a defined interface that lets two software components communicate cleanly."),
        ("what is json", "JSON is a lightweight human-readable text format for structured key-value and array data."),
        ("what is 2 + 2", "2 + 2 equals 4."),
        ("what is 10 * 5", "10 * 5 equals 50."),
        ("what is 100 / 4", "100 / 4 equals 25."),
        ("count to five", "1, 2, 3, 4, 5."),
        ("what is the capital of france", "The capital of France is Paris."),
        ("what is the capital of japan", "The capital of Japan is Tokyo."),
        ("why is the sky blue", "Sunlight scatters off air molecules, and shorter blue wavelengths scatter much more than red ones."),
        ("what is photosynthesis", "Photosynthesis is how plants turn sunlight, water, and carbon dioxide into sugar and oxygen."),
        ("what is gravity", "Gravity is the fundamental force that attracts objects with mass toward one another."),

        // Creativity, jokes & helpful advice
        ("tell me a joke", "Why do Rust programmers never get lost? Because the borrow checker always tracks where they move!"),
        ("tell me another joke", "Why did the neural network go to therapy? It had too many unresolved gradients."),
        ("write a haiku", "Silicon wakes up,\nAttention flows through layers,\nNext token appears."),
        ("write a haiku about rust", "Zero cost abstractions,\nMemory safe by design,\nCargo builds with speed."),
        ("give me motivation", "Every big system starts as one small working prototype. Keep iterating one step at a time!"),
        ("help me focus", "Pick one clear task, set a 25-minute timer, close extra tabs, and finish just the first step."),
        ("give me a coding tip", "Make it compile and pass a small test first, then refactor for clarity and speed."),
        ("how do i learn rust", "Read The Rust Book, write small CLI tools, and practice reading compiler messages carefully."),
        ("recommend a project", "Build a small search tool, a key-value store, or a custom transformer chatbot in Rust!"),
        ("hello world in rust", "fn main() { println!(\"Hello, world!\"); }"),

        // Paraphrases & variations for better generalization
        ("hey there", "Hey there! What would you like to ask me?"),
        ("greetings", "Greetings! I am ready to chat."),
        ("tell me about yourself", "I am RGT, a lightweight generative transformer built in Rust and trained locally on GPU."),
        ("tell me about rust", "Rust combines low-level control with strong compile-time safety guarantees."),
        ("explain attention", "Attention lets a transformer connect each token to the most relevant earlier tokens."),
        ("explain transformers", "Transformers predict the next token using stacked causal self-attention and MLP blocks."),
        ("explain gpu training", "GPU training parallelizes matrix multiplications across thousands of cores for fast gradient updates."),
        ("what is machine learning", "Machine learning trains models from data patterns instead of hard-coding every rule by hand."),
        ("what is deep learning", "Deep learning uses multi-layer neural networks to learn hierarchical representations from data."),
        ("are you smart", "I am a compact local model, so I know a focused set of topics well and keep learning from data."),
        ("goodbye", "Goodbye! Come back anytime you want to chat or train more."),
        ("nice to meet you", "Nice to meet you too! How can I help today?"),
    ];

    let mut samples: Vec<String> = pairs.iter().map(|(u, b)| format_turn(u, b)).collect();

    // Add a few multi-turn dialogues so the model learns context across turns.
    let multi_turns: &[&str] = &[
        "<|user|>\nhi\n<|bot|>\nHello! How can I help you today?<|eos|>\n<|user|>\nwho are you\n<|bot|>\nI am RGT, a compact decoder-only transformer chatbot written in Rust using Burn and WGPU.<|eos|>",
        "<|user|>\nwhat is rust\n<|bot|>\nRust is a systems programming language focused on memory safety, concurrency, and C-like speed.<|eos|>\n<|user|>\nwhat is cargo\n<|bot|>\nCargo is Rust's package manager and build tool for managing crates, builds, and tests.<|eos|>",
        "<|user|>\nwhat is a transformer\n<|bot|>\nA transformer is a neural network architecture that uses self-attention to process sequences in parallel.<|eos|>\n<|user|>\nwhat is temperature\n<|bot|>\nTemperature scales logits before softmax: lower values are focused and higher values are more creative.<|eos|>",
        "<|user|>\ntell me a joke\n<|bot|>\nWhy do Rust programmers never get lost? Because the borrow checker always tracks where they move!<|eos|>\n<|user|>\nthanks\n<|bot|>\nYou are welcome! Let me know if you need anything else.<|eos|>",
        "<|user|>\nare you running on a gpu\n<|bot|>\nYes! I train and generate tokens on your local GPU via Burn and WGPU compute shaders.<|eos|>\n<|user|>\ndo you run on amd gpu\n<|bot|>\nYes! WGPU compiles compute shaders to Vulkan or DirectX 12, so AMD GPUs work out of the box.<|eos|>",
    ];

    for &mt in multi_turns {
        samples.push(mt.to_string());
    }

    samples
}

/// Load custom dialogues from a text file.
///
/// Supports either:
/// - Pre-formatted lines containing `<|user|>` and `<|bot|>`, or
/// - `User: ...` / `Bot: ...` pairs separated by blank lines, or
/// - Plain `prompt => reply` lines, or
/// - Raw paragraphs (wrapped as `<|user|> continue\n<|bot|> ...<|eos|>`).
pub fn load_dialogues_from_file<P: AsRef<Path>>(path: P) -> io::Result<Vec<String>> {
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();

    if raw.contains(USER_TOKEN) && raw.contains(BOT_TOKEN) {
        for chunk in raw.split(EOS_TOKEN) {
            let trimmed = chunk.trim();
            if !trimmed.is_empty() && trimmed.contains(USER_TOKEN) && trimmed.contains(BOT_TOKEN) {
                out.push(format!("{trimmed}{EOS_TOKEN}"));
            }
        }
        return Ok(out);
    }

    // Try `prompt => reply` format line by line
    let arrow_lines: Vec<&str> = raw.lines().filter(|l| l.contains("=>")).collect();
    if !arrow_lines.is_empty() {
        for line in arrow_lines {
            if let Some((u, b)) = line.split_once("=>") {
                if !u.trim().is_empty() && !b.trim().is_empty() {
                    out.push(format_turn(u, b));
                }
            }
        }
        return Ok(out);
    }

    // Fallback: treat non-empty blocks as completion text
    for block in raw.split("\n\n") {
        let trimmed = block.trim();
        if !trimmed.is_empty() {
            out.push(format_turn("continue", trimmed));
        }
    }

    Ok(out)
}

/// Dataset split into fixed-shape `[max_seq_len]` input/target token sequences.
pub struct ChatDataset {
    pub train: Vec<(Vec<i32>, Vec<i32>)>,
    pub val: Vec<(Vec<i32>, Vec<i32>)>,
}

impl ChatDataset {
    /// Fit the tokenizer on training prompts and replies only. Newlines prevent
    /// BPE from merging a frequently repeated sentence into a single token.
    pub fn from_chat_examples(
        dialogues: &[String],
        vocab_size: usize,
        max_seq_len: usize,
    ) -> (BpeTokenizer, Self) {
        assert!(
            dialogues.len() >= 2,
            "--chat-data needs at least two dialogues"
        );
        let words: Vec<_> = dialogues
            .iter()
            .enumerate()
            .filter(|(i, _)| !Self::is_validation(*i, dialogues.len()))
            .flat_map(|(_, dialogue)| dialogue.split_inclusive(char::is_whitespace))
            .collect();
        let tokenizer = BpeTokenizer::train(&words.join("\n"), vocab_size);
        let dataset = Self::chat_with_tokenizer(dialogues, &tokenizer, max_seq_len);
        (tokenizer, dataset)
    }

    fn is_validation(index: usize, count: usize) -> bool {
        index % 10 == 9 || (count < 10 && count > 1 && index + 1 == count)
    }

    /// Evaluate with the checkpoint's vocabulary and the original chat loss mask.
    pub fn chat_with_tokenizer(
        dialogues: &[String],
        tokenizer: &BpeTokenizer,
        max_seq_len: usize,
    ) -> Self {
        let mut train = Vec::new();
        let mut val = Vec::new();
        for (i, dialogue) in dialogues.iter().enumerate() {
            let ids = tokenizer.encode(dialogue);
            let bot = ids
                .iter()
                .position(|&id| id == BOT_ID)
                .expect("missing bot marker");
            let len = ids.len() - 1;
            assert!(
                len <= max_seq_len,
                "Dialogue {} needs --seq-len of at least {len} to keep its complete reply",
                i + 1
            );
            let mut x = vec![PAD_ID as i32; max_seq_len];
            let mut y = vec![PAD_ID as i32; max_seq_len];
            for j in 0..len {
                x[j] = ids[j] as i32;
                // The prompt is context. Score the reply, including its end marker.
                if j > bot {
                    y[j] = ids[j + 1] as i32;
                }
            }
            if Self::is_validation(i, dialogues.len()) {
                val.push((x, y));
            } else {
                train.push((x, y));
            }
        }
        Self { train, val }
    }

    pub fn build(dialogues: &[String], tokenizer: &BpeTokenizer, max_seq_len: usize) -> Self {
        let mut pairs = Vec::with_capacity(dialogues.len());

        for d in dialogues {
            let mut ids = tokenizer.encode(d);
            if ids.len() < 2 {
                continue;
            }
            // Keep up to max_seq_len + 1 tokens so inputs and shifted targets have length max_seq_len.
            if ids.len() > max_seq_len + 1 {
                ids.truncate(max_seq_len + 1);
            }

            let actual_len = ids.len() - 1;
            let mut x = vec![PAD_ID as i32; max_seq_len];
            let mut y = vec![PAD_ID as i32; max_seq_len];
            for i in 0..actual_len {
                x[i] = ids[i] as i32;
                y[i] = ids[i + 1] as i32;
            }
            pairs.push((x, y));
        }

        // Deterministic 90/10 split so validation loss stays comparable across runs.
        let mut train = Vec::new();
        let mut val = Vec::new();
        let count = pairs.len();
        for (i, item) in pairs.into_iter().enumerate() {
            if Self::is_validation(i, count) {
                val.push(item);
            } else {
                train.push(item);
            }
        }

        Self { train, val }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::EOS_ID;

    #[test]
    fn chat_examples_score_replies_and_keep_validation_out_of_bpe() {
        let dialogues = [format_turn("hi", "Hello!"), format_turn("zzzzzz", "Hello!")];
        let (tokenizer, dataset) = ChatDataset::from_chat_examples(&dialogues, 512, 32);
        assert_eq!(dataset.train.len(), 1);
        assert_eq!(dataset.val.len(), 1);
        assert_eq!(tokenizer.encode("zzzzzz").len(), 6);

        let (x, y) = &dataset.train[0];
        let prefix = tokenizer.encode("<|user|>\nhi\n<|bot|>\n");
        let start = prefix.len() - 1;
        assert!(y[..start].iter().all(|&id| id == PAD_ID as i32));
        assert_eq!(x[start], *prefix.last().unwrap() as i32);
        let targets: Vec<_> = y
            .iter()
            .map(|&id| id as u32)
            .filter(|&id| id != PAD_ID)
            .collect();
        assert_eq!(tokenizer.decode(&targets, true), "Hello!<|eos|>");
    }

    #[test]
    fn chat_corpus_fits_the_documented_context() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/chat.txt");
        let dialogues = load_dialogues_from_file(path).unwrap();
        let (_, dataset) = ChatDataset::from_chat_examples(&dialogues, 1024, 32);
        assert_eq!(dataset.train.len() + dataset.val.len(), dialogues.len());
        assert!(!dataset.val.is_empty());
    }

    #[test]
    fn dataset_shapes_and_shift() {
        let dialogues = builtin_dialogues();
        let corpus = dialogues.join("\n");
        let tok = BpeTokenizer::train(&corpus, 512);
        let ds = ChatDataset::build(&dialogues, &tok, 64);
        assert!(!ds.train.is_empty());
        assert!(!ds.val.is_empty());
        let (x, y) = &ds.train[0];
        assert_eq!(x.len(), 64);
        assert_eq!(y.len(), 64);
        assert_eq!(x[1], y[0]);
        assert!(y.contains(&(EOS_ID as i32)));
    }
}
