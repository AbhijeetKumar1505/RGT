use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::config::Config;
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::lr_scheduler::cosine::CosineAnnealingLrSchedulerConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::store::ModuleRecord;
use burn::tensor::{Device, Int, Shape, Tensor, TensorData};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use crate::data::{ChatDataset, builtin_dialogues, load_dialogues_from_file};
use crate::model::{ChatModelConfig, ChatTransformer};
use crate::tokenizer::{BOT_TOKEN, BpeTokenizer, EOS_ID, PAD_ID, USER_TOKEN};

pub struct TrainOptions {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub dropout: f64,
    pub lr: f64,
    pub data_path: Option<String>,
    pub chat_only: bool,
    pub out_dir: String,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            epochs: 100,
            batch_size: 24,
            max_seq_len: 72,
            vocab_size: 384,
            d_model: 128,
            d_ff: 384,
            n_heads: 4,
            n_layers: 3,
            dropout: 0.1,
            lr: 2.0e-3,
            data_path: None,
            chat_only: false,
            out_dir: "checkpoints".to_string(),
        }
    }
}

/// Initialize Burn's WGPU device and print the selected GPU adapter details.
pub fn init_gpu_device(autodiff: bool) -> (Device, String) {
    let (device, setup) = Device::wgpu_options()
        // On RX 6500M/Vulkan, batching dispatches corrupts the key/value
        // projections. Keep each dispatch separate, including during validation.
        .tasks_max(1)
        .init_with_setup()
        .expect("Failed to initialize WGPU GPU device");

    let info = setup.adapter.get_info();
    let gpu_desc = format!(
        "{} ({:?}, {:?}, {} {})",
        info.name, info.device_type, info.backend, info.driver, info.driver_info
    );

    let device = if autodiff {
        device.autodiff()
    } else {
        device
    };

    (device, gpu_desc)
}

pub fn run_training(opts: TrainOptions) {
    let (device, gpu_desc) = init_gpu_device(true);
    println!("GPU Device : {gpu_desc}");

    let mut dialogues = if opts.chat_only {
        Vec::new()
    } else {
        builtin_dialogues()
    };
    if let Some(ref path) = opts.data_path {
        let extra = load_dialogues_from_file(path)
            .unwrap_or_else(|e| panic!("Failed to load dataset from {path}: {e}"));
        println!("Loaded {} custom dialogues from {path}", extra.len());
        dialogues.extend(extra);
    }

    let (tokenizer, dataset) = if opts.chat_only {
        ChatDataset::from_chat_examples(&dialogues, opts.vocab_size, opts.max_seq_len)
    } else {
        let tokenizer = BpeTokenizer::train(&dialogues.join("\n"), opts.vocab_size);
        let dataset = ChatDataset::build(&dialogues, &tokenizer, opts.max_seq_len);
        (tokenizer, dataset)
    };
    let actual_vocab = tokenizer.vocab_size();
    println!(
        "Corpus     : {} dialogues, BPE vocab size = {}",
        dialogues.len(),
        actual_vocab
    );

    println!(
        "Dataset    : {} train sequences, {} val sequences (seq_len = {})",
        dataset.train.len(),
        dataset.val.len(),
        opts.max_seq_len
    );

    let model_cfg = ChatModelConfig::new(actual_vocab)
        .with_max_seq_len(opts.max_seq_len)
        .with_d_model(opts.d_model)
        .with_d_ff(opts.d_ff)
        .with_n_heads(opts.n_heads)
        .with_n_layers(opts.n_layers)
        .with_dropout(opts.dropout);

    let mut model = model_cfg.init(&device);
    println!(
        "Model      : {} layers, {} heads, d_model={}, params={:.2}M",
        opts.n_layers,
        opts.n_heads,
        opts.d_model,
        model.num_params() as f64 / 1_000_000.0
    );

    let loss_fn = CrossEntropyLossConfig::new()
        .with_pad_tokens(Some(vec![PAD_ID as usize]))
        .init(&device);

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(0.01)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let steps_per_epoch = dataset.train.len().div_ceil(opts.batch_size).max(1);
    let total_steps = (opts.epochs * steps_per_epoch).max(1);
    let mut scheduler = CosineAnnealingLrSchedulerConfig::new(opts.lr, total_steps)
        .with_min_lr(opts.lr * 0.05)
        .init()
        .expect("Invalid LR scheduler config");

    let mut rng = StdRng::seed_from_u64(42);
    let mut indices: Vec<usize> = (0..dataset.train.len()).collect();

    let out_dir = Path::new(&opts.out_dir);
    fs::create_dir_all(out_dir).expect("Failed to create checkpoint directory");
    model_cfg
        .save(out_dir.join("model_config.json"))
        .expect("Failed to save model_config.json");
    tokenizer
        .save(out_dir.join("tokenizer.txt"))
        .expect("Failed to save tokenizer.txt");

    let mut best_val_loss = f64::INFINITY;
    let train_start = Instant::now();

    println!("\nStarting GPU training for {} epochs ({total_steps} steps)...", opts.epochs);

    for epoch in 1..=opts.epochs {
        let ep_start = Instant::now();
        indices.shuffle(&mut rng);

        let mut train_loss = LossStats::default();

        for chunk in indices.chunks(opts.batch_size) {
            let (inputs, targets, tokens) =
                make_batch(&dataset.train, chunk, opts.max_seq_len, &device);
            let [b, t] = inputs.dims();

            let logits = model.forward(inputs);
            let loss = loss_fn.forward(
                logits.reshape([b * t, actual_vocab]),
                targets.reshape([b * t]),
            );

            let loss_val = loss
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("Failed to read loss")[0];

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            let current_lr = scheduler.step();
            model = optimizer.step(current_lr, model, grads);

            train_loss.add_batch(loss_val, tokens);
        }

        if epoch == 1 || epoch % 10 == 0 || epoch == opts.epochs {
            let val = eval_loss(&model, &dataset.val, opts.batch_size, &device);
            let val_loss = val.mean();

            let ep_ms = ep_start.elapsed().as_millis();
            let marker = if val_loss < best_val_loss {
                best_val_loss = val_loss;
                save_weights_to(&model, &out_dir.join("model_best_val.mpk"));
                " *best_val*"
            } else {
                ""
            };

            println!(
                "Epoch {epoch:>3}/{} | train_loss: {:.4} | val_loss: {val_loss:.4} | val_ppl: {:.3} | val_tokens: {} | {ep_ms}ms{marker}",
                opts.epochs, train_loss.mean(), val.perplexity(), val.tokens
            );

            if epoch % 30 == 0 || epoch == opts.epochs {
                let sample = quick_reply(&model, &tokenizer, "who are you", &device, &mut rng);
                println!("  [sample] User: who are you -> Bot: {sample}");
            }
        }
    }

    // Always save the final converged model as model.mpk for chat/inference.
    let pre_save_train_eval = eval_loss(&model, &dataset.train, opts.batch_size, &device).mean();
    save_weights(&model, out_dir);
    let (reloaded, _, _) = load_checkpoint(out_dir, &device);
    let post_load_train_eval = eval_loss(&reloaded, &dataset.train, opts.batch_size, &device).mean();
    println!(
        "Diagnostics: train_eval(pre-save) = {pre_save_train_eval:.4}, train_eval(post-load) = {post_load_train_eval:.4}"
    );

    println!(
        "\nTraining finished in {:.2}s (best val_loss = {best_val_loss:.4}). Saved to '{}'.",
        train_start.elapsed().as_secs_f32(),
        out_dir.display()
    );
}

fn save_weights(model: &ChatTransformer, out_dir: &Path) {
    save_weights_to(model, &out_dir.join("model.mpk"));
}

fn save_weights_to(model: &ChatTransformer, path: &Path) {
    model
        .valid()
        .into_record()
        .save(path)
        .expect("Failed to save model weights");
}

pub fn load_checkpoint(
    checkpoint_dir: &Path,
    device: &Device,
) -> (ChatTransformer, BpeTokenizer, ChatModelConfig) {
    let cfg = ChatModelConfig::load(checkpoint_dir.join("model_config.json"))
        .expect("Failed to load model_config.json (run training first)");
    let tokenizer = BpeTokenizer::load(checkpoint_dir.join("tokenizer.txt"))
        .expect("Failed to load tokenizer.txt (run training first)");
    let record = ModuleRecord::load(checkpoint_dir.join("model.mpk"))
        .expect("Failed to load model.mpk (run training first)");
    let model = cfg
        .init(device)
        .try_load_record(record)
        .expect("Failed to apply model checkpoint record");
    (model, tokenizer, cfg)
}

pub fn quick_reply(
    model: &ChatTransformer,
    tokenizer: &BpeTokenizer,
    prompt: &str,
    device: &Device,
    rng: &mut StdRng,
) -> String {
    let formatted = format!("{USER_TOKEN}\n{}\n{BOT_TOKEN}\n", prompt.trim());
    let prompt_ids = tokenizer.encode(&formatted);
    let out_ids = model.generate(&prompt_ids, 48, 0.2, 10, EOS_ID, PAD_ID, device, rng);
    tokenizer.decode(&out_ids, false).trim().to_string()
}

#[derive(Default)]
pub struct LossStats {
    total_nll: f64,
    pub tokens: usize,
}

impl LossStats {
    fn add_batch(&mut self, mean_loss: f32, tokens: usize) {
        // Burn averages over non-padding targets. Undo that reduction before combining batches.
        self.total_nll += f64::from(mean_loss) * tokens as f64;
        self.tokens += tokens;
    }

    pub fn mean(&self) -> f64 {
        self.total_nll / self.tokens as f64
    }

    pub fn perplexity(&self) -> f64 {
        self.mean().exp()
    }
}

pub fn eval_loss(
    model: &ChatTransformer,
    val_data: &[(Vec<i32>, Vec<i32>)],
    batch_size: usize,
    device: &Device,
) -> LossStats {
    let loss_fn = CrossEntropyLossConfig::new()
        .with_pad_tokens(Some(vec![PAD_ID as usize]))
        .init(device);
    let valid_model = model.valid();
    let indices: Vec<usize> = (0..val_data.len()).collect();
    let mut stats = LossStats::default();

    for chunk in indices.chunks(batch_size) {
        let (inputs, targets, tokens) = make_batch(val_data, chunk, model.max_seq_len, device);
        if tokens == 0 {
            continue;
        }
        let [b, t] = inputs.dims();
        let logits = valid_model.forward(inputs);
        let loss = loss_fn.forward(
            logits.reshape([b * t, model.vocab_size]),
            targets.reshape([b * t]),
        );
        let val = loss
            .into_data()
            .try_to_vec::<f32>()
            .expect("Failed to read val loss")[0];
        stats.add_batch(val, tokens);
    }

    stats
}

fn make_batch(
    data: &[(Vec<i32>, Vec<i32>)],
    indices: &[usize],
    seq_len: usize,
    device: &Device,
) -> (Tensor<2, Int>, Tensor<2, Int>, usize) {
    let b = indices.len();
    let mut xs = Vec::with_capacity(b * seq_len);
    let mut ys = Vec::with_capacity(b * seq_len);
    for &idx in indices {
        xs.extend_from_slice(&data[idx].0);
        ys.extend_from_slice(&data[idx].1);
    }
    let shape = Shape::new([b, seq_len]);
    let tokens = ys.iter().filter(|&&id| id != PAD_ID as i32).count();
    let x_tensor = Tensor::<2, Int>::from_data(TensorData::new(xs, shape.clone()), device);
    let y_tensor = Tensor::<2, Int>::from_data(TensorData::new(ys, shape), device);
    (x_tensor, y_tensor, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_weights_each_scored_token_equally() {
        let device = Device::flex();
        let examples = vec![
            (vec![1; 8], vec![0, 0, 3, 2, 0, 0, 0, 0]),
            (vec![1; 8], vec![2; 8]),
        ];
        let (_, _, short) = make_batch(&examples, &[0], 8, &device);
        let (_, _, long) = make_batch(&examples, &[1], 8, &device);
        let mut stats = LossStats::default();
        stats.add_batch(1.0, short);
        stats.add_batch(3.0, long);
        assert_eq!(stats.tokens, 10);
        assert_eq!(stats.mean(), 2.6);
        assert_eq!(stats.perplexity(), 2.6_f64.exp());
    }
}
