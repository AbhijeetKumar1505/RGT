use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

pub const PAD_TOKEN: &str = "<|pad|>";
pub const BOS_TOKEN: &str = "<|bos|>";
pub const EOS_TOKEN: &str = "<|eos|>";
pub const USER_TOKEN: &str = "<|user|>";
pub const BOT_TOKEN: &str = "<|bot|>";

pub const PAD_ID: u32 = 0;
pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const USER_ID: u32 = 3;
pub const BOT_ID: u32 = 4;

const SPECIAL_TOKENS: [(&str, u32); 5] = [
    (PAD_TOKEN, PAD_ID),
    (BOS_TOKEN, BOS_ID),
    (EOS_TOKEN, EOS_ID),
    (USER_TOKEN, USER_ID),
    (BOT_TOKEN, BOT_ID),
];

const NUM_SPECIAL: usize = 5;
const NUM_BYTES: usize = 256;

/// Byte-level BPE tokenizer with fixed special tokens and zero unknown tokens.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    merges: Vec<(u32, u32, u32)>,
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    vocab: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    /// Train a BPE tokenizer on `corpus` up to `target_vocab_size` tokens.
    pub fn train(corpus: &str, target_vocab_size: usize) -> Self {
        let mut vocab = Self::base_vocab();
        let min_vocab = NUM_SPECIAL + NUM_BYTES;
        let target_vocab = target_vocab_size.max(min_vocab);

        // Split corpus around special tokens so merges never cross special boundaries.
        let mut segments: Vec<Vec<u32>> = Self::split_special(corpus)
            .into_iter()
            .filter_map(|seg| match seg {
                Segment::Special(_) => None,
                Segment::Text(t) if !t.is_empty() => Some(
                    t.as_bytes()
                        .iter()
                        .map(|&b| (NUM_SPECIAL + b as usize) as u32)
                        .collect(),
                ),
                Segment::Text(_) => None,
            })
            .collect();

        let mut merges = Vec::new();
        let mut merge_ranks = HashMap::new();

        while vocab.len() < target_vocab {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for seq in &segments {
                for w in seq.windows(2) {
                    // Never merge across whitespace->non-whitespace boundaries inside words
                    // unless both are non-newline, which keeps newlines clean.
                    if Self::is_newline_token(&vocab, w[0]) || Self::is_newline_token(&vocab, w[1])
                    {
                        continue;
                    }
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += 1;
                }
            }

            let best = pair_counts
                .into_iter()
                .filter(|(_, count)| *count >= 2)
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

            let Some(((a, b), _count)) = best else {
                break;
            };

            let new_id = vocab.len() as u32;
            let mut merged_bytes = vocab[a as usize].clone();
            merged_bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(merged_bytes);

            let rank = merges.len();
            merges.push((a, b, new_id));
            merge_ranks.insert((a, b), (rank, new_id));

            for seq in &mut segments {
                *seq = Self::apply_merge(seq, a, b, new_id);
            }
        }

        Self {
            merges,
            merge_ranks,
            vocab,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode text (including special tokens like `<|user|>`, `<|bot|>`, `<|eos|>`) to IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for seg in Self::split_special(text) {
            match seg {
                Segment::Special(id) => out.push(id),
                Segment::Text(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    let mut ids: Vec<u32> = t
                        .as_bytes()
                        .iter()
                        .map(|&b| (NUM_SPECIAL + b as usize) as u32)
                        .collect();
                    self.bpe_merge(&mut ids);
                    out.extend(ids);
                }
            }
        }
        out
    }

    /// Decode token IDs back into UTF-8 text. Special tokens are omitted unless `keep_special` is true.
    pub fn decode(&self, ids: &[u32], keep_special: bool) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            let idx = id as usize;
            if idx < NUM_SPECIAL {
                if keep_special {
                    flush_bytes(&mut byte_buf, &mut out);
                    let tok = SPECIAL_TOKENS
                        .iter()
                        .find(|(_, sid)| *sid == id)
                        .map(|(s, _)| *s)
                        .unwrap_or("");
                    out.push_str(tok);
                }
            } else if idx < self.vocab.len() {
                byte_buf.extend_from_slice(&self.vocab[idx]);
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        out
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut content = String::new();
        content.push_str(&format!("v1 {}\n", self.merges.len()));
        for &(a, b, id) in &self.merges {
            content.push_str(&format!("{a} {b} {id}\n"));
        }
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, content)
    }

    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let mut lines = raw.lines();
        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty tokenizer file"))?;
        if !header.starts_with("v1 ") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unsupported tokenizer header",
            ));
        }

        let mut vocab = Self::base_vocab();
        let mut merges = Vec::new();
        let mut merge_ranks = HashMap::new();

        for line in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Malformed merge line",
                ));
            }
            let a: u32 = parts[0].parse().map_err(invalid_data)?;
            let b: u32 = parts[1].parse().map_err(invalid_data)?;
            let id: u32 = parts[2].parse().map_err(invalid_data)?;

            let mut merged_bytes = vocab[a as usize].clone();
            merged_bytes.extend_from_slice(&vocab[b as usize]);
            if vocab.len() != id as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Non-sequential merge ID",
                ));
            }
            vocab.push(merged_bytes);
            let rank = merges.len();
            merges.push((a, b, id));
            merge_ranks.insert((a, b), (rank, id));
        }

        Ok(Self {
            merges,
            merge_ranks,
            vocab,
        })
    }

    fn base_vocab() -> Vec<Vec<u8>> {
        let mut vocab = Vec::with_capacity(NUM_SPECIAL + NUM_BYTES);
        for (tok, _) in SPECIAL_TOKENS {
            vocab.push(tok.as_bytes().to_vec());
        }
        for b in 0..=255u8 {
            vocab.push(vec![b]);
        }
        vocab
    }

    fn is_newline_token(vocab: &[Vec<u8>], id: u32) -> bool {
        vocab
            .get(id as usize)
            .is_some_and(|bytes| bytes.contains(&b'\n'))
    }

    fn bpe_merge(&self, ids: &mut Vec<u32>) {
        loop {
            if ids.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_pair = None;

            for w in ids.windows(2) {
                if let Some(&(rank, new_id)) = self.merge_ranks.get(&(w[0], w[1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((w[0], w[1], new_id));
                    }
                }
            }

            let Some((a, b, new_id)) = best_pair else {
                break;
            };
            *ids = Self::apply_merge(ids, a, b, new_id);
        }
    }

    fn apply_merge(seq: &[u32], a: u32, b: u32, new_id: u32) -> Vec<u32> {
        let mut next = Vec::with_capacity(seq.len());
        let mut i = 0;
        while i < seq.len() {
            if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                next.push(new_id);
                i += 2;
            } else {
                next.push(seq[i]);
                i += 1;
            }
        }
        next
    }

    fn split_special(text: &str) -> Vec<Segment<'_>> {
        let mut segments = Vec::new();
        let mut rest = text;

        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, u32)> = None;
            for &(tok, id) in &SPECIAL_TOKENS {
                if let Some(pos) = rest.find(tok) {
                    if earliest.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                        earliest = Some((pos, tok, id));
                    }
                }
            }

            match earliest {
                Some((pos, tok, id)) => {
                    if pos > 0 {
                        segments.push(Segment::Text(&rest[..pos]));
                    }
                    segments.push(Segment::Special(id));
                    rest = &rest[pos + tok.len()..];
                }
                None => {
                    segments.push(Segment::Text(rest));
                    break;
                }
            }
        }

        segments
    }
}

enum Segment<'a> {
    Text(&'a str),
    Special(u32),
}

fn invalid_data<E: std::error::Error + Send + Sync + 'static>(err: E) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bpe_and_specials() {
        let corpus = "<|user|> hello rust world\n<|bot|> hello there! rust is fast.<|eos|>\n\
                      <|user|> hello rust\n<|bot|> rust runs on gpu.<|eos|>";
        let tok = BpeTokenizer::train(corpus, 300);
        let sample = "<|user|> hello rust world\n<|bot|> rust is fast.<|eos|>";
        let ids = tok.encode(sample);
        assert_eq!(ids[0], USER_ID);
        assert!(ids.contains(&BOT_ID));
        assert_eq!(*ids.last().unwrap(), EOS_ID);
        assert_eq!(tok.decode(&ids, true), sample);
    }
}
