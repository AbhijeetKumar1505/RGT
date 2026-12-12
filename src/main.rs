mod data;
mod model;
mod tokenizer;
mod train;

use std::env;
use std::io::{self, Write};
use std::path::Path;

use burn::tensor::Device;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::tokenizer::{BOT_TOKEN, EOS_ID, EOS_TOKEN, PAD_ID, USER_TOKEN};
use crate::train::{TrainOptions, init_gpu_device, load_checkpoint, run_training};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("auto");

    match cmd {
        "train" => {
            let opts = parse_train_args(&args[1..]);
            run_training(opts);
        }
        "test" | "test-prompts" => {
            let (ckpt_dir, temp, top_k, max_tokens, cpu) = parse_chat_args(&args[1..]);
            run_test_prompts(&ckpt_dir, temp, top_k, max_tokens, cpu);
        }
        "debug-check" => {
            run_debug_check();
        }
        "chat" => {
            let (ckpt_dir, temp, top_k, max_tokens, cpu) = parse_chat_args(&args[1..]);
            run_chat_repl(&ckpt_dir, temp, top_k, max_tokens, cpu);
        }
        "auto" => {
            let opts = TrainOptions::default();
            let ckpt_path = Path::new(&opts.out_dir).join("model.mpk");
            if !ckpt_path.exists() {
                run_training(opts);
            }
            run_test_prompts("checkpoints", 0.2, 8, 64, false);
            run_chat_repl("checkpoints", 0.3, 10, 64, false);
        }
        "-h" | "--help" | "help" => print_help(),
        other => {
            eprintln!("Unknown command '{other}'.");
            print_help();
            std::process::exit(1);
        }
    }
}

fn run_debug_check() {
    use burn::module::Module;
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::store::ModuleRecord;
    use burn::tensor::{Int, Shape, Tensor, TensorData};
    use crate::data::{ChatDataset, builtin_dialogues};

    let (device, gpu_desc) = init_gpu_device(false);
    println!("GPU Device: {gpu_desc}");
    let (model, tokenizer, cfg) = load_checkpoint(Path::new("checkpoints"), &device);
    let model = model.valid();

    // 1. Causality check: changing tokens at index >= 5 must NOT change logits at index 4!
    let mut seq_a = vec![PAD_ID as i32; cfg.max_seq_len];
    let mut seq_b = vec![PAD_ID as i32; cfg.max_seq_len];
    for i in 0..5 {
        seq_a[i] = (i + 10) as i32;
        seq_b[i] = (i + 10) as i32;
    }
    seq_a[5] = 20;
    seq_b[5] = 99;
    seq_b[6] = 100;

    let ta = Tensor::<2, Int>::from_data(TensorData::new(seq_a, Shape::new([1, cfg.max_seq_len])), &device);
    let tb = Tensor::<2, Int>::from_data(TensorData::new(seq_b, Shape::new([1, cfg.max_seq_len])), &device);
    let la = model.forward(ta).slice([0..1, 4..5, 0..cfg.vocab_size]).into_data().try_to_vec::<f32>().unwrap();
    let lb = model.forward(tb).slice([0..1, 4..5, 0..cfg.vocab_size]).into_data().try_to_vec::<f32>().unwrap();
    let causal_diff = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("1) Causality max_diff at pos 4 (should be 0): {causal_diff}");

    // 2. Save/Load round-trip check
    let rec = model.clone().into_record().into_bytes().unwrap();
    let model2 = cfg.init(&device).try_load_record(ModuleRecord::from_bytes(rec).unwrap()).unwrap().valid();
    let seq_test: Vec<i32> = (0..cfg.max_seq_len).map(|i| (i % 50 + 5) as i32).collect();
    let tt = Tensor::<2, Int>::from_data(TensorData::new(seq_test, Shape::new([1, cfg.max_seq_len])), &device);
    let l1 = model.forward(tt.clone()).into_data().try_to_vec::<f32>().unwrap();
    let l2 = model2.forward(tt).into_data().try_to_vec::<f32>().unwrap();
    let save_diff = l1.iter().zip(&l2).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("2) Save/Load max_diff (should be 0): {save_diff}");

    // 3. Eval loss of loaded checkpoint on training dataset!
    let dialogues = builtin_dialogues();
    let ds = ChatDataset::build(&dialogues, &tokenizer, cfg.max_seq_len);
    let loss_fn = CrossEntropyLossConfig::new()
        .with_pad_tokens(Some(vec![PAD_ID as usize]))
        .init(&device);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (x, y) in &ds.train {
        xs.extend_from_slice(x);
        ys.extend_from_slice(y);
    }
    let b = ds.train.len();
    for run in 1..=3 {
        let tx = Tensor::<2, Int>::from_data(TensorData::new(xs.clone(), Shape::new([b, cfg.max_seq_len])), &device);
        let ty = Tensor::<2, Int>::from_data(TensorData::new(ys.clone(), Shape::new([b, cfg.max_seq_len])), &device);
        let logits = model.forward(tx);
        let loss = loss_fn.forward(logits.reshape([b * cfg.max_seq_len, cfg.vocab_size]), ty.reshape([b * cfg.max_seq_len]));
        let loss_val = loss.into_data().try_to_vec::<f32>().unwrap()[0];
        println!("3.{run}) Loaded checkpoint train_set eval loss (b={b}): {loss_val:.4}");
    }

    // 3b. Eval with batch_size = 24 and batch_size = 1
    let mut sum24 = 0.0f32;
    let mut cnt24 = 0usize;
    for chunk in ds.train.chunks(24) {
        let mut xs24 = Vec::new();
        let mut ys24 = Vec::new();
        for (x, y) in chunk {
            xs24.extend_from_slice(x);
            ys24.extend_from_slice(y);
        }
        let cb = chunk.len();
        let tx24 = Tensor::<2, Int>::from_data(TensorData::new(xs24, Shape::new([cb, cfg.max_seq_len])), &device);
        let ty24 = Tensor::<2, Int>::from_data(TensorData::new(ys24, Shape::new([cb, cfg.max_seq_len])), &device);
        let logits24 = model.forward(tx24);
        let loss24 = loss_fn.forward(logits24.reshape([cb * cfg.max_seq_len, cfg.vocab_size]), ty24.reshape([cb * cfg.max_seq_len]));
        sum24 += loss24.into_data().try_to_vec::<f32>().unwrap()[0];
        cnt24 += 1;
    }
    println!("3b) Loaded checkpoint train_set eval loss (b=24): {:.4}", sum24 / cnt24 as f32);

    // 4. Inspect token IDs and top-1 predicted next token on "who are you"
    let prompt = format!("{USER_TOKEN}\nwho are you\n{BOT_TOKEN}\n");
    let pids = tokenizer.encode(&prompt);
    println!("4) Prompt IDs ({}): {:?}", pids.len(), pids);
    let mut buf = vec![PAD_ID as i32; cfg.max_seq_len];
    for (i, &id) in pids.iter().enumerate() {
        buf[i] = id as i32;
    }
    let tp = Tensor::<2, Int>::from_data(TensorData::new(buf, Shape::new([1, cfg.max_seq_len])), &device);
    let lp = model.forward(tp).slice([0..1, (pids.len() - 1)..pids.len(), 0..cfg.vocab_size]).into_data().try_to_vec::<f32>().unwrap();
    let mut ranked: Vec<(usize, f32)> = lp.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (tok, score) in ranked.iter().take(5) {
        println!("   top tok {tok} ({:?}) logit={score:.3}", tokenizer.decode(&[*tok as u32], true));
    }
}

fn inference_device(cpu: bool) -> Device {
    if cpu {
        println!("CPU Device : Burn Flex");
        return Device::flex();
    }
    let (device, gpu_desc) = init_gpu_device(false);
    println!("GPU Device : {gpu_desc}");
    device
}

fn run_test_prompts(ckpt_dir: &str, temp: f32, top_k: usize, max_tokens: usize, cpu: bool) {
    let device = inference_device(cpu);
    let (model, tokenizer, cfg) = load_checkpoint(Path::new(ckpt_dir), &device);
    let mut rng = StdRng::seed_from_u64(123);

    let prompts = [
        "hello",
        "who are you",
        "are you running on a gpu",
        "do you run on amd gpu",
        "what is rust",
        "what is a transformer",
        "tell me a joke",
        "what is 2 + 2",
    ];

    println!("\n=== RGT Chatbot Verification Prompts (temp={temp}, top_k={top_k}) ===");
    for prompt in prompts {
        let formatted = format!("{USER_TOKEN}\n{prompt}\n{BOT_TOKEN}\n");
        let prompt_ids = tokenizer.encode(&formatted);
        let out_ids = model.generate(
            &prompt_ids,
            max_tokens.min(cfg.max_seq_len),
            temp,
            top_k,
            EOS_ID,
            PAD_ID,
            &device,
            &mut rng,
        );
        let reply = tokenizer.decode(&out_ids, false).trim().to_string();
        println!("User: {prompt}");
        println!("Bot : {reply}\n");
    }
}

fn run_chat_repl(ckpt_dir: &str, temp: f32, top_k: usize, max_tokens: usize, cpu: bool) {
    let device = inference_device(cpu);
    let (model, tokenizer, cfg) = load_checkpoint(Path::new(ckpt_dir), &device);
    let mut rng = StdRng::from_entropy();

    println!("\n=== RGT Interactive Chatbot (type 'exit' or 'quit' to stop, '/reset' to clear history) ===");
    let mut history = String::new();

    loop {
        print!("You > ");
        io::stdout().flush().ok();

        let mut line = String::new();
        if io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "exit" | "quit" | "/quit" | "/exit") {
            println!("Bye!");
            break;
        }
        if input == "/reset" {
            history.clear();
            println!("[history cleared]");
            continue;
        }

        let turn_prefix = if history.is_empty() {
            format!("{USER_TOKEN}\n{input}\n{BOT_TOKEN}\n")
        } else {
            format!("{history}\n{USER_TOKEN}\n{input}\n{BOT_TOKEN}\n")
        };

        let mut prompt_ids = tokenizer.encode(&turn_prefix);
        // Keep enough room for generation within max_seq_len; fall back to single-turn if needed.
        if prompt_ids.len() + 24 > cfg.max_seq_len {
            history.clear();
            let single = format!("{USER_TOKEN}\n{input}\n{BOT_TOKEN}\n");
            prompt_ids = tokenizer.encode(&single);
        }

        let out_ids = model.generate(
            &prompt_ids,
            max_tokens.min(cfg.max_seq_len),
            temp,
            top_k,
            EOS_ID,
            PAD_ID,
            &device,
            &mut rng,
        );
        let reply = tokenizer.decode(&out_ids, false).trim().to_string();
        println!("Bot > {reply}");

        history.push_str(&format!(
            "{}{USER_TOKEN}\n{input}\n{BOT_TOKEN}\n{reply}{EOS_TOKEN}",
            if history.is_empty() { "" } else { "\n" }
        ));
    }
}

fn parse_train_args(args: &[String]) -> TrainOptions {
    let mut opts = TrainOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" if i + 1 < args.len() => {
                opts.epochs = args[i + 1].parse().expect("Invalid --epochs");
                i += 2;
            }
            "--batch-size" if i + 1 < args.len() => {
                opts.batch_size = args[i + 1].parse().expect("Invalid --batch-size");
                i += 2;
            }
            "--seq-len" if i + 1 < args.len() => {
                opts.max_seq_len = args[i + 1].parse().expect("Invalid --seq-len");
                i += 2;
            }
            "--vocab-size" if i + 1 < args.len() => {
                opts.vocab_size = args[i + 1].parse().expect("Invalid --vocab-size");
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                opts.lr = args[i + 1].parse().expect("Invalid --lr");
                i += 2;
            }
            "--data" | "--chat-data" if i + 1 < args.len() => {
                if opts.data_path.is_some() {
                    eprintln!("Choose one dataset using --data or --chat-data.");
                    std::process::exit(1);
                }
                opts.chat_only = args[i] == "--chat-data";
                opts.data_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                opts.out_dir = args[i + 1].clone();
                i += 2;
            }
            other => {
                eprintln!("Unknown train flag '{other}'");
                std::process::exit(1);
            }
        }
    }
    opts
}

fn parse_chat_args(args: &[String]) -> (String, f32, usize, usize, bool) {
    let mut ckpt = "checkpoints".to_string();
    let mut temp = 0.25f32;
    let mut top_k = 8usize;
    let mut max_tokens = 64usize;
    let mut cpu = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cpu" => {
                cpu = true;
                i += 1;
            }
            "--checkpoint" if i + 1 < args.len() => {
                ckpt = args[i + 1].clone();
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().expect("Invalid --temp");
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().expect("Invalid --top-k");
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().expect("Invalid --max-tokens");
                i += 2;
            }
            other => {
                eprintln!("Unknown chat/test flag '{other}'");
                std::process::exit(1);
            }
        }
    }
    (ckpt, temp, top_k, max_tokens, cpu)
}

fn print_help() {
    println!(
        "RGT - Rust Generative Transformer Chatbot (Burn + WGPU)\n\n\
         USAGE:\n\
           cargo run --release -- train [--epochs N] [--batch-size N] [--seq-len N] [--vocab-size N] [--lr F] [--data path.txt | --chat-data path.txt] [--out dir]\n\
           cargo run --release -- test [--checkpoint dir] [--cpu] [--temp F] [--top-k N] [--max-tokens N]\n\
           cargo run --release -- chat [--checkpoint dir] [--cpu] [--temp F] [--top-k N] [--max-tokens N]\n"
    );
}
