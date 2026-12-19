use burn::config::Config;
use burn::module::Module;
use burn::nn::{
    Dropout, DropoutConfig, Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig,
    Linear, LinearConfig,
    activation::ActivationConfig,
    attention::generate_autoregressive_mask,
    transformer::{TransformerEncoder, TransformerEncoderConfig},
};
use burn::tensor::{Device, Int, Tensor, TensorData, Shape};
use rand::Rng;

/// Configuration for the decoder-only GPT-style chat transformer.
#[derive(Config, Debug)]
pub struct ChatModelConfig {
    pub vocab_size: usize,
    #[config(default = 96)]
    pub max_seq_len: usize,
    #[config(default = 192)]
    pub d_model: usize,
    #[config(default = 768)]
    pub d_ff: usize,
    #[config(default = 6)]
    pub n_heads: usize,
    #[config(default = 4)]
    pub n_layers: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

impl ChatModelConfig {
    pub fn init(&self, device: &Device) -> ChatTransformer {
        let init_std = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        let token_emb = EmbeddingConfig::new(self.vocab_size, self.d_model)
            .with_initializer(init_std.clone())
            .init(device);
        let pos_emb = EmbeddingConfig::new(self.max_seq_len, self.d_model)
            .with_initializer(init_std.clone())
            .init(device);
        let emb_drop = DropoutConfig::new(self.dropout).init();

        let encoder =
            TransformerEncoderConfig::new(self.d_model, self.d_ff, self.n_heads, self.n_layers)
                .with_dropout(self.dropout)
                .with_norm_first(true)
                .with_activation(ActivationConfig::Gelu)
                .with_initializer(init_std.clone())
                .init(device);

        let ln_f = LayerNormConfig::new(self.d_model).init(device);
        let lm_head = LinearConfig::new(self.d_model, self.vocab_size)
            .with_bias(false)
            .with_initializer(init_std)
            .init(device);

        ChatTransformer {
            token_emb,
            pos_emb,
            emb_drop,
            encoder,
            ln_f,
            lm_head,
            vocab_size: self.vocab_size,
            max_seq_len: self.max_seq_len,
        }
    }
}

/// Decoder-only causal generative transformer for chat.
#[derive(Module, Debug)]
pub struct ChatTransformer {
    pub token_emb: Embedding,
    pub pos_emb: Embedding,
    pub emb_drop: Dropout,
    pub encoder: TransformerEncoder,
    pub ln_f: LayerNorm,
    pub lm_head: Linear,
    pub vocab_size: usize,
    pub max_seq_len: usize,
}

impl ChatTransformer {
    /// Forward pass returning logits of shape `[batch_size, seq_len, vocab_size]`.
    pub fn forward(&self, input_ids: Tensor<2, Int>) -> Tensor<3> {
        self.forward_observed(input_ids, |_, _| {})
    }

    /// Use the same forward path for diagnostics and generation. The no-op
    /// observer in normal use never reads activations back from the GPU.
    pub fn forward_observed(
        &self,
        input_ids: Tensor<2, Int>,
        mut observe: impl FnMut(&str, &Tensor<3>),
    ) -> Tensor<3> {
        let [batch_size, seq_len] = input_ids.dims();
        let device = input_ids.device();

        let pos_ids = Self::position_ids(&input_ids);
        let tok = self.token_emb.forward(input_ids);
        let pos = self.pos_emb.forward(pos_ids);
        observe("token embeddings", &tok);
        observe("position embeddings", &pos);
        let mut x = self.emb_drop.forward(tok + pos);

        let mask = generate_autoregressive_mask(batch_size, seq_len, &device);
        for layer in &self.encoder.layers {
            x = layer.forward(x, None, Some(mask.clone()));
            observe("transformer block", &x);
        }
        let x = self.ln_f.forward(x);
        observe("final norm", &x);
        self.lm_head.forward(x)
    }

    pub fn position_ids(input: &Tensor<2, Int>) -> Tensor<2, Int> {
        let [batch_size, seq_len] = input.dims();
        Tensor::<1, Int>::arange(0..seq_len as i64, &input.device())
            .unsqueeze::<2>()
            .expand([batch_size, seq_len])
    }

    /// Autoregressively generate new tokens until `eos_id` or `max_new_tokens`.
    pub fn generate<R: Rng>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        eos_id: u32,
        pad_id: u32,
        device: &Device,
        rng: &mut R,
    ) -> Vec<u32> {
        // Put module into validation mode (disables dropout and strips autodiff tracking).
        let model = self.valid();
        let mut context: Vec<u32> = prompt_ids.to_vec();
        let mut generated = Vec::new();

        for _ in 0..max_new_tokens {
            let start = context.len().saturating_sub(self.max_seq_len);
            let window = &context[start..];
            let seq_len = window.len();
            if seq_len == 0 {
                break;
            }

            let ints: Vec<i32> = {
                let mut buf = vec![pad_id as i32; self.max_seq_len];
                for (i, &id) in window.iter().enumerate() {
                    buf[i] = id as i32;
                }
                buf
            };
            let input = Tensor::<2, Int>::from_data(
                TensorData::new(ints, Shape::new([1, self.max_seq_len])),
                device,
            );

            let logits = model.forward(input);
            let last_logits = logits
                .slice([0..1, (seq_len - 1)..seq_len, 0..self.vocab_size])
                .reshape([self.vocab_size]);

            let mut scores = last_logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("Failed to read logits from GPU");

            // Prevent generating padding tokens.
            if (pad_id as usize) < scores.len() {
                scores[pad_id as usize] = f32::NEG_INFINITY;
            }

            let next_id = sample_next_token(&scores, temperature, top_k, rng);
            if next_id == eos_id {
                break;
            }
            context.push(next_id);
            generated.push(next_id);
        }

        generated
    }
}

fn sample_next_token<R: Rng>(logits: &[f32], temperature: f32, top_k: usize, rng: &mut R) -> u32 {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / temperature))
        .collect();

    if top_k > 0 && top_k < indexed.len() {
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        indexed.truncate(top_k);
    }

    let max_logit = indexed
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);

    let mut probs = Vec::with_capacity(indexed.len());
    let mut sum = 0.0f32;
    for &(idx, v) in &indexed {
        let p = if v.is_finite() {
            (v - max_logit).exp()
        } else {
            0.0
        };
        sum += p;
        probs.push((idx, p));
    }

    if sum <= 0.0 {
        return indexed[0].0 as u32;
    }

    let r: f32 = rng.gen_range(0.0..sum);
    let mut cum = 0.0f32;
    for &(idx, p) in &probs {
        cum += p;
        if r <= cum {
            return idx as u32;
        }
    }
    probs.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
}
