//! Порт `lilnormalizer/onnx_infer.py` (MIT): 3 ONNX-графи (encoder, spans, decoder_step),
//! CRF Viterbi, KV-к(auth)ований авторегресивний декодер, вікна та склеювання.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use ndarray::{concatenate, Array, Array1, Array2, ArrayD, Axis, CowArray, IxDyn};
use ort::{
    environment::Environment,
    session::{Session, SessionBuilder},
    GraphOptimizationLevel, Value,
};
use serde::Deserialize;

use crate::vocab::{token_span_to_chars, Vocab, BOS, EOS};
use crate::windowing::{merge_spans, plan_windows, splice, MAX_LEN, OVERLAP};

#[derive(Debug, Deserialize)]
struct Config {
    vocab_chars: String,
    crf: Crf,
    #[serde(default = "default_ctx")]
    ctx: usize,
    #[serde(default = "default_max_decode")]
    max_decode: usize,
    #[serde(default = "default_max_len")]
    max_len: usize,
    #[serde(default = "default_overlap")]
    overlap: usize,
    #[serde(default = "default_d")]
    d: usize,
}

#[derive(Debug, Deserialize)]
struct Crf {
    trans: Vec<Vec<f32>>,
    start: Vec<f32>,
    end: Vec<f32>,
}

fn default_ctx() -> usize { 48 }
fn default_max_decode() -> usize { 256 }
fn default_max_len() -> usize { MAX_LEN }
fn default_overlap() -> usize { OVERLAP }
fn default_d() -> usize { 256 }

pub struct OnnxNormalizer {
    _env: Arc<Environment>,
    enc: Session,
    sp: Session,
    dec: Session,
    vocab: Vocab,
    crf: Crf,
    ctx: usize,
    max_decode: usize,
    max_len: usize,
    overlap: usize,
    d: usize,
}

impl OnnxNormalizer {
    /// Завантажити `config.json`, `encoder.onnx`, `spans.onnx`, `decoder_step.onnx` з `onnx/`.
    pub fn open(dir: impl AsRef<Path>, intra_threads: i16) -> Result<Self> {
        let dir = dir.as_ref();
        // Підтримуємо розкладки:
        // 1) dir/onnx/{config.json,*.onnx}  (HF/сервер)
        // 2) dir/{config.json,*.onnx}       (плоска)
        let onnx_dir = if dir.join("onnx").join("config.json").is_file() {
            dir.join("onnx")
        } else if dir.join("config.json").is_file() {
            dir.to_path_buf()
        } else {
            dir.join("onnx")
        };
        let cfg: Config = serde_json::from_str(
            &std::fs::read_to_string(onnx_dir.join("config.json"))
                .with_context(|| format!("read {}", onnx_dir.join("config.json").display()))?,
        )
        .context("parse lilnormalizer config.json")?;
        let env = Arc::new(
            Environment::builder()
                .with_name("lilstudio-normalizer")
                .build()
                .context("create ONNX Runtime environment")?,
        );
        let load = |env: &Arc<Environment>, name: &str| -> Result<Session> {
            let path = onnx_dir.join(name);
            SessionBuilder::new(env)?
                .with_intra_threads(intra_threads.max(1))?
                .with_inter_threads(1)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_model_from_file(&path)
                .with_context(|| format!("load {}", path.display()))
        };
        let enc = load(&env, "encoder.onnx")?;
        let sp = load(&env, "spans.onnx")?;
        let dec = load(&env, "decoder_step.onnx")?;
        Ok(Self {
            _env: env,
            enc,
            sp,
            dec,
            vocab: Vocab::new(&cfg.vocab_chars),
            crf: cfg.crf,
            ctx: cfg.ctx,
            max_decode: cfg.max_decode,
            max_len: cfg.max_len,
            overlap: cfg.overlap,
            d: cfg.d,
        })
    }

    /// Вербалізувати текст (числа, дати, одиниці, абревіатури, англіцизми).
    pub fn normalize(&self, text: &str) -> Result<String> {
        if text.is_empty() {
            return Ok(String::new());
        }
        let wins = plan_windows(text, self.max_len, self.overlap);
        let mut found: Vec<(usize, usize, String)> = Vec::new();
        for w in wins {
            let chunk: String = text.chars().skip(w.start).take(w.end - w.start).collect();
            let (ids, offs) = self.vocab.encode(&chunk);
            if ids.is_empty() {
                continue;
            }
            let l_len = ids.len();
            let ids_arr = Array2::from_shape_vec((1, l_len), ids.clone())?;
            let mask_arr = Array2::from_elem((1, l_len), true);
            let alloc = self.enc.allocator();
            let ids_cow = CowArray::from(ids_arr).into_dyn();
            let mask_cow = CowArray::from(mask_arr.clone()).into_dyn();
            let mut enc_named: Vec<(&str, Value)> = vec![
                ("ids", Value::from_array(alloc, &ids_cow)?),
                ("mask", Value::from_array(alloc, &mask_cow)?),
            ];
            let enc_ordered: Vec<Value> = self.enc.inputs.iter().map(|inp| {
                let pos = enc_named.iter().position(|(n, _)| *n == inp.name)
                    .with_context(|| format!("missing encoder input `{}`", inp.name))?;
                Ok(enc_named.remove(pos).1)
            }).collect::<Result<_>>()?;
            let enc_out = self.enc.run(enc_ordered).context("run encoder")?;
            let hidden = extract_f32(&self.enc, &enc_out, "hidden")?;
            let emissions = extract_f32(&self.enc, &enc_out, "emissions")?;
            let em2 = emissions
                .index_axis(Axis(0), 0)
                .to_owned()
                .into_dimensionality::<ndarray::Ix2>()?;
            let path = viterbi(&self.crf, &em2, l_len);
            let spans_tok = spans_from_tags(&path);

            let mut sb: Vec<i64> = Vec::new();
            let mut ss: Vec<i64> = Vec::new();
            let mut se: Vec<i64> = Vec::new();
            let mut meta: Vec<(usize, usize)> = Vec::new();
            for (ts, te) in spans_tok {
                let (cs, ce) = token_span_to_chars(&offs, chunk.chars().count(), ts, te);
                let cs = cs + w.start;
                let ce = ce + w.start;
                if w.core_lo <= cs && cs < w.core_hi {
                    sb.push(0);
                    ss.push(ts as i64);
                    se.push(te as i64);
                    meta.push((cs, ce));
                }
            }
            if sb.is_empty() {
                continue;
            }
            let n = sb.len();
            let win_w: i64 = ss
                .iter()
                .zip(se.iter())
                .map(|(&s, &e)| {
                    (l_len as i64).min(e + self.ctx as i64) - 0.max(s - self.ctx as i64)
                })
                .max()
                .unwrap_or(1);

            let h_dyn = hidden.into_dyn();
            let mask_dyn = mask_arr.into_dyn();
            let sb_arr = Array1::from(sb).into_dyn();
            let ss_arr = Array1::from(ss.clone()).into_dyn();
            let se_arr = Array1::from(se.clone()).into_dyn();
            let win_w_arr = Array1::from(vec![win_w]).into_dyn();
            let alloc = self.sp.allocator();
            let hidden_cow = CowArray::from(h_dyn);
            let mask_cow2 = CowArray::from(mask_dyn);
            let sb_cow = CowArray::from(sb_arr);
            let ss_cow = CowArray::from(ss_arr);
            let se_cow = CowArray::from(se_arr);
            let win_w_cow = CowArray::from(win_w_arr);
            let mut sp_named: Vec<(&str, Value)> = vec![
                ("hidden", Value::from_array(alloc, &hidden_cow)?),
                ("mask", Value::from_array(alloc, &mask_cow2)?),
                ("sb", Value::from_array(alloc, &sb_cow)?),
                ("ss", Value::from_array(alloc, &ss_cow)?),
                ("se", Value::from_array(alloc, &se_cow)?),
                ("win_w", Value::from_array(alloc, &win_w_cow)?),
            ];
            let sp_ordered: Vec<Value> = self.sp.inputs.iter().map(|inp| {
                let pos = sp_named.iter().position(|(n, _)| *n == inp.name)
                    .with_context(|| format!("missing spans input `{}`", inp.name))?;
                Ok(sp_named.remove(pos).1)
            }).collect::<Result<_>>()?;
            let sp_out = self.sp.run(sp_ordered).context("run spans")?;
            let cls_logits = extract_f32(&self.sp, &sp_out, "cls")?;
            let attrs: Vec<ArrayD<f32>> = ["case", "gender", "number", "animacy", "mode"]
                .iter()
                .map(|name| extract_f32(&self.sp, &sp_out, name))
                .collect::<Result<_>>()?;
            let prefix = extract_f32(&self.sp, &sp_out, "prefix")?;
            let mut mem_mask = extract_bool(&self.sp, &sp_out, "mem_mask")?;
            let mut cross_k = extract_f32(&self.sp, &sp_out, "cross_k")?;
            let mut cross_v = extract_f32(&self.sp, &sp_out, "cross_v")?;
            let _ = attrs; // атрибути потрібні лише для аналізу, не для виводу

            let dh = cross_k.shape()[4];
            let dec_layers = cross_k.shape()[0];
            let heads = cross_k.shape()[2];
            let zeros_vec = Array2::<f32>::zeros((n, self.d));
            let zeros_tok = Array1::<i64>::zeros(n);
            let bos_tok = Array1::from_elem(n, BOS);

            // pos=0: prefix token 0
            let (_, mut pk, mut pv) = self.dec_step(
                &zeros_tok,
                &prefix.index_axis(Axis(1), 0).to_owned().into_dyn(),
                true,
                0,
                &Array::<f32, _>::from_shape_vec((dec_layers, n, heads, 1, dh), vec![0.0; dec_layers*n*heads*1*dh])?.into_dyn(),
                &Array::<f32, _>::from_shape_vec((dec_layers, n, heads, 1, dh), vec![0.0; dec_layers*n*heads*1*dh])?.into_dyn(),
                &Array1::from_elem(1, false),
                &cross_k,
                &cross_v,
                &mem_mask,
            )?;
            // pos=1: prefix token 1
            let (_, k1, v1) = self.dec_step(
                &zeros_tok,
                &prefix.index_axis(Axis(1), 1).to_owned().into_dyn(),
                true,
                1,
                &pk,
                &pv,
                &Array1::from_elem(1, true),
                &cross_k,
                &cross_v,
                &mem_mask,
            )?;
            pk = concatenate(Axis(3), &[pk.view(), k1.view()])?.into_owned();
            pv = concatenate(Axis(3), &[pv.view(), v1.view()])?.into_owned();
            // pos=2: BOS
            let (mut logits, k2, v2) = self.dec_step(
                &bos_tok,
                &zeros_vec.into_dyn(),
                false,
                2,
                &pk,
                &pv,
                &Array1::from_elem(2, true),
                &cross_k,
                &cross_v,
                &mem_mask,
            )?;
            pk = concatenate(Axis(3), &[pk.view(), k2.view()])?.into_owned();
            pv = concatenate(Axis(3), &[pv.view(), v2.view()])?.into_owned();

            let max_lens: Vec<usize> = ss
                .iter()
                .zip(se.iter())
                .map(|(&s, &e)| (16 * (e - s) as usize + 32).min(self.max_decode))
                .collect();
            let mut active: Vec<usize> = (0..n).collect();
            let mut outs: Vec<Vec<i64>> = vec![Vec::new(); n];
            let mut pos: i64 = 3;
            let mut t: usize = 0;
            while !active.is_empty() {
                let cur_n = active.len();
                let mut next_toks = Vec::with_capacity(cur_n);
                let mut keep_j = Vec::new();
                for (j, &n_idx) in active.iter().enumerate() {
                    let tk = if t >= max_lens[n_idx] {
                        EOS
                    } else {
                        argmax_row(&logits, j)
                    };
                    if tk == EOS {
                        continue;
                    }
                    outs[n_idx].push(tk);
                    keep_j.push(j);
                    next_toks.push(tk);
                }
                if keep_j.is_empty() {
                    break;
                }
                if keep_j.len() < active.len() {
                    pk = select_n(&pk, &keep_j)?;
                    pv = select_n(&pv, &keep_j)?;
                    cross_k = select_n(&cross_k, &keep_j)?;
                    cross_v = select_n(&cross_v, &keep_j)?;
                    mem_mask = select_rows(&mem_mask, &keep_j)?;
                    active = keep_j.iter().map(|&j| active[j]).collect();
                }
                let p_len = pk.shape()[3];
                let (l2, k2b, v2b) = self.dec_step(
                    &Array1::from(next_toks),
                    &Array2::<f32>::zeros((active.len(), self.d)).into_dyn(),
                    false,
                    pos,
                    &pk,
                    &pv,
                    &Array1::from_elem(p_len, true),
                    &cross_k,
                    &cross_v,
                    &mem_mask,
                )?;
                logits = l2;
                pk = concatenate(Axis(3), &[pk.view(), k2b.view()])?.into_owned();
                pv = concatenate(Axis(3), &[pv.view(), v2b.view()])?.into_owned();
                pos += 1;
                t += 1;
            }
            let _ = cls_logits;
            for (j, (cs, ce)) in meta.into_iter().enumerate() {
                let norm = self.vocab.decode(&outs[j]);
                found.push((cs, ce, norm));
            }
        }
        let sp = merge_spans(found);
        Ok(splice(text, &sp))
    }

    #[allow(clippy::too_many_arguments)]
    fn dec_step(
        &self,
        tok_id: &Array1<i64>,
        prefix_vec: &ArrayD<f32>,
        use_prefix: bool,
        pos: i64,
        past_k: &ArrayD<f32>,
        past_v: &ArrayD<f32>,
        past_valid: &Array1<bool>,
        cross_k: &ArrayD<f32>,
        cross_v: &ArrayD<f32>,
        mem_mask: &ArrayD<bool>,
    ) -> Result<(ArrayD<f32>, ArrayD<f32>, ArrayD<f32>)> {
        let alloc = self.dec.allocator();
        let tok_id = CowArray::from(tok_id.clone()).into_dyn();
        let prefix_vec = CowArray::from(prefix_vec.to_owned());
        let use_prefix = CowArray::from(Array1::from_elem(1, use_prefix)).into_dyn();
        let pos_a = CowArray::from(Array1::from(vec![pos])).into_dyn();
        let past_k = CowArray::from(past_k.clone()).into_dyn();
        let past_v = CowArray::from(past_v.clone()).into_dyn();
        let past_valid = CowArray::from(past_valid.clone()).into_dyn();
        let cross_k = CowArray::from(cross_k.clone()).into_dyn();
        let cross_v = CowArray::from(cross_v.clone()).into_dyn();
        let mem_mask = CowArray::from(mem_mask.clone()).into_dyn();
        let mut named: Vec<(&str, Value)> = vec![
            ("tok_id", Value::from_array(alloc, &tok_id)?),
            ("prefix_vec", Value::from_array(alloc, &prefix_vec)?),
            ("use_prefix", Value::from_array(alloc, &use_prefix)?),
            ("pos", Value::from_array(alloc, &pos_a)?),
            ("past_k", Value::from_array(alloc, &past_k)?),
            ("past_v", Value::from_array(alloc, &past_v)?),
            ("past_valid", Value::from_array(alloc, &past_valid)?),
            ("cross_k", Value::from_array(alloc, &cross_k)?),
            ("cross_v", Value::from_array(alloc, &cross_v)?),
            ("mem_mask", Value::from_array(alloc, &mem_mask)?),
        ];
        let ordered: Vec<Value> = self
            .dec
            .inputs
            .iter()
            .map(|inp| {
                let pos = named
                    .iter()
                    .position(|(n, _)| *n == inp.name)
                    .with_context(|| format!("missing input `{}`", inp.name))?;
                Ok(named.remove(pos).1)
            })
            .collect::<Result<_>>()?;
        let out = self.dec.run(ordered).context("run decoder_step")?;
        Ok((
            extract_f32(&self.dec, &out, "logits")?,
            extract_f32(&self.dec, &out, "step_k")?,
            extract_f32(&self.dec, &out, "step_v")?,
        ))
    }
}


fn select_n(arr: &ArrayD<f32>, keep_j: &[usize]) -> Result<ArrayD<f32>> {
    // arr: [L, Ncur, H, P, D], keep_j - індекси рядків у поточному батчі.
    let shape = arr.shape().to_vec();
    let ncur = shape[1];
    let inner = shape[2] * shape[3] * shape[4];
    let mut out = Vec::with_capacity(shape[0] * keep_j.len() * inner);
    let arr = arr.as_standard_layout();
    let slice = arr.as_slice().context("select_n expects contiguous array")?;
    for l in 0..shape[0] {
        for &j in keep_j {
            anyhow::ensure!(j < ncur, "select_n index {j} >= {ncur}");
            let start = ((l * ncur) + j) * inner;
            out.extend_from_slice(&slice[start..start + inner]);
        }
    }
    let mut new_shape = shape;
    new_shape[1] = keep_j.len();
    Ok(Array::from_shape_vec(IxDyn(&new_shape), out)?)
}

fn select_rows(arr: &ArrayD<bool>, keep_j: &[usize]) -> Result<ArrayD<bool>> {
    let shape = arr.shape().to_vec(); // [Ncur,W]
    let ncur = shape[0];
    let w = shape[1];
    let arr = arr.as_standard_layout();
    let slice = arr.as_slice().context("select_rows expects contiguous array")?;
    let mut out = Vec::with_capacity(keep_j.len() * w);
    for &j in keep_j {
        anyhow::ensure!(j < ncur, "select_rows index {j} >= {ncur}");
        let start = j * w;
        out.extend_from_slice(&slice[start..start + w]);
    }
    Ok(Array::from_shape_vec(IxDyn(&[keep_j.len(), w]), out)?)
}

fn argmax_row(logits: &ArrayD<f32>, row: usize) -> i64 {
    logits
        .index_axis(Axis(0), row)
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as i64)
        .unwrap_or(EOS)
}

fn extract_f32(session: &Session, outputs: &[ort::Value<'_>], name: &str) -> Result<ArrayD<f32>> {
    let idx = session
        .outputs
        .iter()
        .position(|o| o.name == name)
        .with_context(|| format!("missing output `{name}`"))?;
    Ok(outputs[idx].try_extract::<f32>()?.view().to_owned())
}

fn extract_bool(session: &Session, outputs: &[ort::Value<'_>], name: &str) -> Result<ArrayD<bool>> {
    let idx = session
        .outputs
        .iter()
        .position(|o| o.name == name)
        .with_context(|| format!("missing output `{name}`"))?;
    Ok(outputs[idx].try_extract::<bool>()?.view().to_owned())
}

fn viterbi(crf: &Crf, em: &Array2<f32>, length: usize) -> Vec<usize> {
    let n = crf.start.len();
    let mut score = crf.start.clone();
    for t in 0..n {
        score[t] += em[[0, t]];
    }
    let mut bps: Vec<Vec<usize>> = Vec::with_capacity(length.saturating_sub(1));
    for t in 1..length {
        let mut bp = vec![0usize; n];
        let mut new_score = vec![f32::NEG_INFINITY; n];
        for to in 0..n {
            let mut best = f32::NEG_INFINITY;
            let mut best_from = 0usize;
            for from in 0..n {
                let v = score[from] + crf.trans[from][to];
                if v > best {
                    best = v;
                    best_from = from;
                }
            }
            bp[to] = best_from;
            new_score[to] = best + em[[t, to]];
        }
        score = new_score;
        bps.push(bp);
    }
    for t in 0..n {
        score[t] += crf.end[t];
    }
    let mut tag = (0..n)
        .max_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0);
    let mut path = vec![tag];
    for t in (0..length.saturating_sub(1)).rev() {
        tag = bps[t][tag];
        path.push(tag);
    }
    path.reverse();
    path
}

fn spans_from_tags(tags: &[usize]) -> Vec<(usize, usize)> {
    // BIOES: O=0, B=1, I=2, E=3, S=4
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (k, &t) in tags.iter().enumerate() {
        match t {
            4 => { // S
                spans.push((k, k + 1));
                start = None;
            }
            1 => { // B
                start = Some(k);
            }
            3 => { // E
                if let Some(s) = start.take() {
                    spans.push((s, k + 1));
                }
            }
            0 => { // O
                start = None;
            }
            2 => { // I
                if start.is_none() {
                    // malformed sequence; ignore
                }
            }
            _ => {}
        }
    }
    spans
}
