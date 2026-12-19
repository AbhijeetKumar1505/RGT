use std::path::Path;

use burn::module::Module;
use burn::store::ModuleRecord;
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::data::{ChatDataset, builtin_dialogues, load_dialogues_from_file};
use crate::model::{ChatModelConfig, ChatTransformer};
use crate::tokenizer::{BOT_TOKEN, BpeTokenizer, PAD_ID, USER_TOKEN};
use crate::train::{eval_loss, init_gpu_device, load_checkpoint};

// A diagnostic threshold for this FP32 model. Always print the measured error.
const TOLERANCE: f32 = 1e-3;

pub fn run(args: &[String], compare_gpu: bool) -> Result<(), String> {
    let mut checkpoint = Path::new("checkpoints");
    let mut data = None;
    let mut chat_only = false;
    for pair in args.chunks(2) {
        let [flag, value] = pair else {
            return Err(format!("Missing value for {}", pair[0]));
        };
        match flag.as_str() {
            "--checkpoint" => checkpoint = Path::new(value),
            "--data" | "--chat-data" if data.is_none() => {
                data = Some(value);
                chat_only = flag == "--chat-data";
            }
            _ => return Err(format!("Unexpected debug-check option: {flag}")),
        }
    }
    let mut dialogues = if chat_only {
        Vec::new()
    } else {
        builtin_dialogues()
    };
    if let Some(path) = data {
        dialogues.extend(load_dialogues_from_file(path).map_err(|err| format!("{path}: {err}"))?);
    }
    let cpu = Device::flex();
    let (reference, tokenizer, cfg) = load_checkpoint(checkpoint, &cpu);
    let dataset = if chat_only {
        ChatDataset::chat_with_tokenizer(&dialogues, &tokenizer, cfg.max_seq_len)
    } else {
        ChatDataset::build(&dialogues, &tokenizer, cfg.max_seq_len)
    };
    if dataset.val.is_empty() {
        return Err("Validation requires at least two usable examples".into());
    }
    let prompt = format!("{USER_TOKEN}\nwho are you\n{BOT_TOKEN}\n");
    let ids = tokenizer.encode(&prompt);
    if ids.len() >= cfg.max_seq_len {
        return Err("The diagnostic prompt needs space for a suffix. Use a longer context.".into());
    }
    println!(
        "Checkpoint {} | who are you | IDs {ids:?}",
        checkpoint.display()
    );
    let mut checks = Checks::default();
    println!("CPU Flex");
    let expected = checks.inspect(&reference.valid(), &cfg, &cpu, &ids, &tokenizer, &dataset);
    if compare_gpu {
        let (gpu, adapter) = init_gpu_device(false);
        println!("WGPU: {adapter}");
        let (candidate, _, _) = load_checkpoint(checkpoint, &gpu);
        let actual = checks.inspect(&candidate.valid(), &cfg, &gpu, &ids, &tokenizer, &dataset);
        println!("CPU versus WGPU");
        for ((name, a), (_, b)) in expected.iter().zip(&actual) {
            checks.compare(name, a, b);
        }
    }
    if let Some(stage) = checks.first_failure {
        return Err(format!("First difference over {TOLERANCE}: {stage}"));
    }
    Ok(())
}

#[derive(Default)]
struct Checks {
    first_failure: Option<String>,
}

impl Checks {
    fn compare(&mut self, name: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{name} shape mismatch");
        let max = a
            .iter()
            .zip(b)
            .map(|(x, y)| {
                if x.is_finite() && y.is_finite() {
                    (x - y).abs()
                } else {
                    f32::INFINITY
                }
            })
            .fold(0.0, f32::max);
        println!("  {name}: max_abs_diff={max:.8}");
        if max > TOLERANCE && self.first_failure.is_none() {
            self.first_failure = Some(name.to_owned());
        }
    }

    fn inspect(
        &mut self,
        model: &ChatTransformer,
        cfg: &ChatModelConfig,
        device: &Device,
        ids: &[u32],
        tokenizer: &BpeTokenizer,
        dataset: &ChatDataset,
    ) -> Vec<(String, Vec<f32>)> {
        let n = cfg.max_seq_len;
        let v = cfg.vocab_size;
        let mut row: Vec<_> = ids.iter().map(|&id| id as i32).collect();
        row.resize(n, PAD_ID as i32);
        let mut changed = row.clone();
        changed[ids.len()..].fill(ids[0] as i32);
        let input = |values: &[i32]| {
            Tensor::<2, Int>::from_data(
                TensorData::new(values.to_vec(), [values.len() / n, n]),
                device,
            )
        };
        let one = input(&row);
        let other = input(&changed);
        let batch = input(&[row, changed].concat());
        let read = |x: Tensor<3>| x.into_data().try_to_vec::<f32>().unwrap();
        let plain = read(model.forward(one.clone()));
        let suffix = read(model.forward(other));
        let prefix = ids.len() * v;
        self.compare("causal prefix", &plain[..prefix], &suffix[..prefix]);
        let paired = read(model.forward(batch.clone()));
        self.compare("single / batch", &plain, &paired[..n * v]);
        self.compare("second row / batch", &suffix, &paired[n * v..]);

        let record = model.clone().into_record().into_bytes().unwrap();
        let restored = cfg
            .init(device)
            .try_load_record(ModuleRecord::from_bytes(record).unwrap())
            .unwrap()
            .valid();
        self.compare(
            "reload single",
            &plain,
            &read(restored.forward(one.clone())),
        );
        self.compare("reload batch", &paired, &read(restored.forward(batch)));

        let mut trace: Vec<(String, Vec<f32>)> = vec![
            (
                "input IDs".into(),
                one.clone().float().into_data().try_to_vec().unwrap(),
            ),
            (
                "position IDs".into(),
                ChatTransformer::position_ids(&one)
                    .float()
                    .into_data()
                    .try_to_vec()
                    .unwrap(),
            ),
        ];
        let mut block = 0;
        let observed = model.forward_observed(one, |name, value| {
            let label = if name == "transformer block" {
                block += 1;
                format!("{name} {block}")
            } else {
                name.to_owned()
            };
            trace.push((label, read(value.clone())));
        });
        self.compare("observed / normal", &plain, &read(observed));
        let mut ranked: Vec<_> = plain[prefix - v..prefix].iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(a.1));
        for &(token, score) in ranked.iter().take(5) {
            println!(
                "  next {token} {:?} {score:.4}",
                tokenizer.decode(&[token as u32], true)
            );
        }
        trace.push(("logits".into(), plain));
        let train = eval_loss(model, &dataset.train, 2, device);
        let val = eval_loss(model, &dataset.val, 2, device);
        println!(
            "  train_loss={:.6} val_loss={:.6} val_ppl={:.6} val_tokens={}",
            train.mean(),
            val.mean(),
            val.perplexity(),
            val.tokens
        );
        trace.push(("validation loss".into(), vec![val.mean() as f32]));
        trace
    }
}
