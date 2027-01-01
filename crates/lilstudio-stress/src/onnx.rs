//! ONNX Runtime інференс `lilstressor-uk` (порт `lilstressor/onnx_infer.py`, Apache-2.0).
//!
//! Входи: `char_ids`, `char_mask`, `vowel_mask`, `upper_mask`, `word_mask`,
//! `uk_word_mask`, `word_hash_ids`, `ngram_ids`; вихід: `stress_logits [1, W, C+1]`.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Array3, CowArray};
use ort::{
    environment::Environment,
    session::{Session, SessionBuilder},
    GraphOptimizationLevel, Value,
};
use serde::Deserialize;

use crate::vocab::{
    char_to_id, encode_char, hash_ngram_ids, hash_word_id, insert_stress_marks, strip_stress_marks,
    tokenize_text, TokenSpan, ACUTE, MAX_NGRAMS_PER_WORD, MAX_WORD_CHARS,
};

#[derive(Debug, Deserialize)]
struct Config {
    #[serde(default = "default_buckets")]
    word_buckets: i64,
    #[serde(default = "default_buckets")]
    ngram_buckets: i64,
    #[serde(default = "default_max_chars")]
    max_word_chars: usize,
    #[serde(default = "default_seq_words")]
    max_seq_words: usize,
}

fn default_buckets() -> i64 { 65536 }
fn default_max_chars() -> usize { MAX_WORD_CHARS }
fn default_seq_words() -> usize { 256 }

pub struct OnnxStressor {
    _env: Arc<Environment>,
    session: Session,
    pub word_buckets: i64,
    pub ngram_buckets: i64,
    pub max_word_chars: usize,
    pub max_seq_words: usize,
    char_map: std::collections::HashMap<char, i64>,
}

impl OnnxStressor {
    pub fn open(dir: impl AsRef<Path>, intra_threads: i16) -> Result<Self> {
        let dir = dir.as_ref();
        let onnx_path = dir.join("model.onnx");
        let cfg: Config = match std::fs::read_to_string(dir.join("config.json")) {
            Ok(raw) => serde_json::from_str(&raw).context("parse lilstressor config.json")?,
            Err(_) => Config {
                word_buckets: default_buckets(),
                ngram_buckets: default_buckets(),
                max_word_chars: default_max_chars(),
                max_seq_words: default_seq_words(),
            },
        };
        let env = Arc::new(
            Environment::builder()
                .with_name("lilstudio-stress")
                .build()
                .context("create ONNX Runtime environment")?,
        );
        let session = SessionBuilder::new(&env)?
            .with_intra_threads(intra_threads.max(1))?
            .with_inter_threads(1)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_model_from_file(&onnx_path)
            .with_context(|| format!("load lilstressor {}", onnx_path.display()))?;

        Ok(Self {
            _env: env,
            session,
            word_buckets: cfg.word_buckets,
            ngram_buckets: cfg.ngram_buckets,
            max_word_chars: cfg.max_word_chars,
            max_seq_words: cfg.max_seq_words,
            char_map: char_to_id(),
        })
    }

    /// Розставити наголоси `U+0301` після наголошених голосних у тексті.
    /// Попередні наголоси вилучаються (`strip_existing=true`).
    pub fn stress_text(&self, text: &str) -> Result<String> {
        self.stress_text_opts(text, true)
    }

    pub fn stress_text_opts(&self, text: &str, strip_existing: bool) -> Result<String> {
        let clean = if strip_existing {
            strip_stress_marks(text)
        } else {
            text.to_string()
        };
        let tokens = tokenize_text(&clean);
        if tokens.is_empty() {
            return Ok(clean);
        }
        let max_words = 180.min(self.max_seq_words).max(1);
        let chunks = chunk_tokens(tokens, max_words);
        let mut positions = Vec::new();
        for chunk in chunks {
            let logits = self.predict_chunk(&chunk)?;
            let pos = decode_chunk_logits(&chunk, &logits);
            positions.extend(pos);
        }
        Ok(insert_stress_marks(&clean, &positions, ACUTE))
    }

    fn predict_chunk(&self, tokens: &[TokenSpan]) -> Result<Vec<f32>> {
        let (feeds, c_width, _g_width) = self.encode_chunk(tokens);
        let char_ids = CowArray::from(feeds.char_ids).into_dyn();
        let char_mask = CowArray::from(feeds.char_mask).into_dyn();
        let vowel_mask = CowArray::from(feeds.vowel_mask).into_dyn();
        let upper_mask = CowArray::from(feeds.upper_mask).into_dyn();
        let word_mask = CowArray::from(feeds.word_mask).into_dyn();
        let uk_word_mask = CowArray::from(feeds.uk_word_mask).into_dyn();
        let word_hash_ids = CowArray::from(feeds.word_hash_ids).into_dyn();
        let ngram_ids = CowArray::from(feeds.ngram_ids).into_dyn();
        let alloc = self.session.allocator();
        let mut named = vec![
            ("char_ids", Value::from_array(alloc, &char_ids)?),
            ("char_mask", Value::from_array(alloc, &char_mask)?),
            ("vowel_mask", Value::from_array(alloc, &vowel_mask)?),
            ("upper_mask", Value::from_array(alloc, &upper_mask)?),
            ("word_mask", Value::from_array(alloc, &word_mask)?),
            ("uk_word_mask", Value::from_array(alloc, &uk_word_mask)?),
            ("word_hash_ids", Value::from_array(alloc, &word_hash_ids)?),
            ("ngram_ids", Value::from_array(alloc, &ngram_ids)?),
        ];
        let ordered: Vec<Value> = self
            .session
            .inputs
            .iter()
            .map(|inp| {
                let pos = named
                    .iter()
                    .position(|(n, _)| *n == inp.name)
                    .with_context(|| format!("missing stressor input `{}`", inp.name))?;
                Ok(named.remove(pos).1)
            })
            .collect::<Result<_>>()?;
        let outputs = self.session.run(ordered).context("run lilstressor-uk")?;
        let idx = self
            .session
            .outputs
            .iter()
            .position(|o| o.name == "stress_logits")
            .context("no stress_logits output")?;
        let tensor = outputs[idx]
            .try_extract::<f32>()
            .context("extract stress_logits")?;
        let view = tensor.view();
        let shape = view.shape();
        if shape.len() != 3 || shape[0] != 1 {
            bail!("unexpected stress_logits shape {shape:?}");
        }
        let expected = [1, tokens.len(), c_width + 1];
        if shape != expected {
            bail!("unexpected stress_logits shape {shape:?}, expected {expected:?}");
        }
        Ok(view.view().iter().copied().collect())
    }

    fn encode_chunk(&self, tokens: &[TokenSpan]) -> (EncodedBatch, usize, usize) {
        let w = tokens.len();
        let mut c = 1usize;
        let mut g = 1usize;
        let mut rows = Vec::with_capacity(w);
        for tok in tokens {
            let surf: String = tok.surface.chars().take(self.max_word_chars).collect();
            let cids: Vec<i64> = surf.chars().map(|ch| encode_char(ch, &self.char_map)).collect();
            let vset: std::collections::HashSet<usize> = tok.vowel_indices.iter().copied().collect();
            let vmask: Vec<bool> = (0..surf.chars().count()).map(|i| vset.contains(&i)).collect();
            let umask: Vec<bool> = surf.chars().map(|ch| ch.is_uppercase()).collect();
            let wh = if tok.is_uk_word {
                hash_word_id(&tok.surface, self.word_buckets)
            } else {
                0
            };
            let ngs = if tok.is_uk_word {
                hash_ngram_ids(&tok.surface, self.ngram_buckets, 3, 5, MAX_NGRAMS_PER_WORD)
            } else {
                Vec::new()
            };
            c = c.max(cids.len().max(1));
            g = g.max(ngs.len().max(1));
            rows.push((cids, vmask, umask, tok.is_uk_word, wh, ngs));
        }
        let mut char_ids = Array3::<i64>::zeros((1, w, c));
        let mut char_mask = Array3::<bool>::from_elem((1, w, c), false);
        let mut vowel_mask = Array3::<bool>::from_elem((1, w, c), false);
        let mut upper_mask = Array3::<bool>::from_elem((1, w, c), false);
        let mut word_mask = Array2::<bool>::from_elem((1, w), false);
        let mut uk_word_mask = Array2::<bool>::from_elem((1, w), false);
        let mut word_hash_ids = Array2::<i64>::zeros((1, w));
        let mut ngram_ids = Array3::<i64>::zeros((1, w, g));
        for (wi, (cids, vmask, umask, is_uk, wh, ngs)) in rows.iter().enumerate() {
            word_mask[[0, wi]] = true;
            uk_word_mask[[0, wi]] = *is_uk;
            word_hash_ids[[0, wi]] = *wh;
            for (ci, &cid) in cids.iter().enumerate() {
                char_ids[[0, wi, ci]] = cid;
                char_mask[[0, wi, ci]] = true;
                vowel_mask[[0, wi, ci]] = vmask[ci];
                upper_mask[[0, wi, ci]] = umask[ci];
            }
            for (gi, &ng) in ngs.iter().enumerate() {
                ngram_ids[[0, wi, gi]] = ng;
            }
        }
        (
            EncodedBatch {
                char_ids,
                char_mask,
                vowel_mask,
                upper_mask,
                word_mask,
                uk_word_mask,
                word_hash_ids,
                ngram_ids,
            },
            c,
            g,
        )
    }
}

struct EncodedBatch {
    char_ids: Array3<i64>,
    char_mask: Array3<bool>,
    vowel_mask: Array3<bool>,
    upper_mask: Array3<bool>,
    word_mask: Array2<bool>,
    uk_word_mask: Array2<bool>,
    word_hash_ids: Array2<i64>,
    ngram_ids: Array3<i64>,
}

fn chunk_tokens(tokens: Vec<TokenSpan>, max_words: usize) -> Vec<Vec<TokenSpan>> {
    let n = tokens.len();
    if n <= max_words {
        return if n == 0 { Vec::new() } else { vec![tokens] };
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < n {
        let mut end = (start + max_words).min(n);
        if end < n {
            for j in (start + max_words / 2 + 1..end).rev() {
                if matches!(tokens[j].surface.as_str(), "." | "!" | "?" | ";") {
                    end = j + 1;
                    break;
                }
            }
        }
        out.push(tokens[start..end].to_vec());
        start = end;
    }
    out
}

/// Порт `decode_chunk_logits` (classification по голосних + опція «без наголосу»).
pub fn decode_chunk_logits(tokens: &[TokenSpan], logits: &[f32]) -> Vec<usize> {
    // logits: flat [W, C+1]
    let cols = logits.len() / tokens.len().max(1);
    if cols < 2 {
        return Vec::new();
    }
    let c = cols - 1;
    let mut positions = Vec::new();
    for (wi, tok) in tokens.iter().enumerate() {
        if !tok.is_uk_word || tok.vowel_indices.is_empty() {
            continue;
        }
        let vi: Vec<usize> = tok.vowel_indices.iter().copied().filter(|&v| v < c).collect();
        if vi.is_empty() {
            continue;
        }
        let vi_len = vi.len();
        let allow_no_stress = tok.hyphen_adjacent || vi_len == 1;
        let mut cand_cols = vi;
        if allow_no_stress {
            cand_cols.push(c);
        }
        let row = &logits[wi * cols..(wi + 1) * cols];
        let max_val = cand_cols.iter().map(|&col| row[col]).fold(f32::NEG_INFINITY, f32::max);
        let mut best_col = cand_cols[0];
        let mut best_val = f32::NEG_INFINITY;
        for &col in &cand_cols {
            let p = (row[col] - max_val).exp();
            if p > best_val {
                best_val = p;
                best_col = col;
            }
        }
        let should_mark = best_col != c && (vi_len >= 2 || tok.hyphen_adjacent);
        if should_mark {
            positions.push(tok.start + best_col);
        }
    }
    positions
}
