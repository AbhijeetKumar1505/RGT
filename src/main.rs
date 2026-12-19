mod data;
mod debug;
mod model;
mod tokenizer;
mod train;

use std::env;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use burn::tensor::{Device, DeviceKind, wgpu::WgpuBackend};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::tokenizer::{BOT_TOKEN, EOS_ID, EOS_TOKEN, PAD_ID, USER_TOKEN};
use crate::train::{TrainOptions, init_gpu_device, load_checkpoint, run_training};

fn main() {
    let mut cli = env::args().skip(1);
    let cmd = cli.next().unwrap_or_else(|| "auto".to_owned());
    let mut args: Vec<_> = cli.collect();
    let gpu = args.iter().any(|arg| arg == "--gpu");
    let software = args.iter().any(|arg| arg == "--software-vulkan");
    if software && (cmd != "chat" || gpu || args.iter().any(|arg| arg == "--cpu")) {
        eprintln!("Use --software-vulkan only with chat and no other device flag.");
        std::process::exit(1);
    }
    if gpu && args.iter().any(|arg| arg == "--cpu") {
        eprintln!("Choose either --cpu or --gpu.");
        std::process::exit(1);
    }
    args.retain(|arg| !matches!(arg.as_str(), "--gpu" | "--cpu" | "--software-vulkan"));
    // Hold the OS lock for the full command. The OS releases it even after a crash.
    let _gpu_lock = gpu.then(|| {
        let path = env::temp_dir().join("rgt-chatbot-gpu.lock");
        let file = File::options().read(true).write(true).create(true).truncate(false)
            .open(path).expect("Cannot open the RGT GPU lock");
        if let Err(err) = file.try_lock() {
            eprintln!("Cannot reserve the GPU for RGT. Check for another RGT job. {err}");
            std::process::exit(1);
        }
        file
    });

    match cmd.as_str() {
        "train" => {
            if !gpu {
                eprintln!("Training requires explicit GPU selection. No training started.");
                std::process::exit(1);
            }
            let opts = parse_train_args(&args);
            run_training(opts);
        }
        "test" | "test-prompts" => {
            let (ckpt_dir, temp, top_k, max_tokens) = parse_chat_args(&args);
            run_test_prompts(&ckpt_dir, temp, top_k, max_tokens, !gpu);
        }
        "debug-check" => {
            if let Err(message) = debug::run(&args, gpu) {
                eprintln!("{message}");
                std::process::exit(1);
            }
        }
        "chat" => {
            let (ckpt_dir, temp, top_k, max_tokens) = parse_chat_args(&args);
            let device = if software {
                // Never fall back to a physical adapter or another graphics API.
                let (device, setup) = Device::wgpu_options()
                    .device_kind(DeviceKind::Cpu)
                    .graphics_api(WgpuBackend::Vulkan)
                    .tasks_max(1)
                    .init_with_setup()
                    .expect("No usable CPU Vulkan adapter");
                let info = setup.adapter.get_info();
                println!("Software device: {} ({:?}, {:?})", info.name, info.device_type, info.backend);
                device
            } else {
                inference_device(!gpu)
            };
            run_chat_repl(&ckpt_dir, temp, top_k, max_tokens, device);
        }
        "auto" => {
            let directory = if Path::new("checkpoints/chat-v1/model.mpk").is_file() {
                "checkpoints/chat-v1"
            } else {
                "checkpoints"
            };
            if !Path::new(directory).join("model.mpk").is_file() {
                print_help();
                return;
            }
            run_chat_repl(directory, 0.0, 8, 64, inference_device(!gpu));
        }
        "-h" | "--help" | "help" => print_help(),
        other => {
            eprintln!("Unknown command '{other}'.");
            print_help();
            std::process::exit(1);
        }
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

fn run_chat_repl(ckpt_dir: &str, temp: f32, top_k: usize, max_tokens: usize, device: Device) {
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

fn parse_chat_args(args: &[String]) -> (String, f32, usize, usize) {
    let mut ckpt = "checkpoints".to_string();
    let mut temp = 0.25f32;
    let mut top_k = 8usize;
    let mut max_tokens = 64usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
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
    (ckpt, temp, top_k, max_tokens)
}

fn print_help() {
    println!(
        "RGT - Rust Generative Transformer Chatbot (Burn + WGPU)\n\n\
         USAGE:\n\
           CPU is the default. GPU work requires --gpu.\n\
           cargo run --release -- train --gpu [--epochs N] [--batch-size N] [--seq-len N] [--vocab-size N] [--lr F] [--data path.txt | --chat-data path.txt] [--out dir]\n\
           cargo run --release -- test [--checkpoint dir] [--cpu | --gpu] [--temp F] [--top-k N] [--max-tokens N]\n\
           cargo run --release -- chat [--checkpoint dir] [--cpu | --gpu | --software-vulkan] [--temp F] [--top-k N] [--max-tokens N]\n\
           cargo run --release -- debug-check [--cpu | --gpu] [--checkpoint dir] [--chat-data path.txt | --data path.txt]\n"
    );
}
