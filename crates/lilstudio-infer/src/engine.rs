//! ONNX Runtime інференс `model.onnx` за контрактом `model.json`.

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use ndarray::{Array, Array2, ArrayD, CowArray, IxDyn};
use ort::{
    environment::Environment,
    session::{Session, SessionBuilder},
    GraphOptimizationLevel, Value,
};

use crate::meta::LilttsMeta;
use crate::speed::SpeedSpec;
use crate::style::StyleMix;

/// Запит на синтез одного підсегмента (вже токенізованого).
#[derive(Debug, Clone)]
pub struct SynthRequest {
    /// Індекси символів у `model.json::symbols`.
    pub tokens: Vec<i64>,
    /// Рівень наголосу для кожного токена (0 для приголосних/неголосних).
    pub stress: Vec<i64>,
    pub voice: String,
    /// Скаляр або вектор довжини `tokens.len()` (`speed_per_symbol=true`).
    pub speed: SpeedSpec,
    pub pitch_shift: f32,
    pub pitch_range: f32,
    pub style: StyleMix,
    /// Масштаб інтенсивності емоцій (зазвичай 0.0–2.0).
    pub style_strength: f32,
}

impl Default for SynthRequest {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            stress: Vec::new(),
            voice: "Siren".into(),
            speed: SpeedSpec::Uniform(1.0),
            pitch_shift: 0.0,
            pitch_range: 1.0,
            style: StyleMix::neutral(),
            style_strength: 1.0,
        }
    }
}

/// Результат синтезу: float32 mono 24 кГц + тривалості токенів (кадри).
#[derive(Debug, Clone)]
pub struct SynthOutput {
    pub audio: Vec<f32>,
    pub durations: Vec<i64>,
}

pub struct LilttsInferencer {
    _env: Arc<Environment>,
    session: Session,
    pub meta: LilttsMeta,
    input_names: Vec<String>,
    output_audio_index: usize,
    output_durations_index: usize,
    intra_threads: i16,
}

impl LilttsInferencer {
    /// Відкрити `model.onnx` і `model.json` з одного каталогу.
    pub fn open(dir: impl AsRef<Path>, intra_threads: i16) -> Result<Self> {
        let dir = dir.as_ref();
        let onnx_path = dir.join("model.onnx");
        let meta = LilttsMeta::from_file(dir.join("model.json"))?;
        let threads = intra_threads.max(1);

        let env = Arc::new(
            Environment::builder()
                .with_name("lilstudio-infer")
                .build()
                .context("create ONNX Runtime environment")?,
        );
        let session = SessionBuilder::new(&env)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_model_from_file(&onnx_path)
            .with_context(|| format!("load {}", onnx_path.display()))?;

        let input_names: Vec<String> = session.inputs.iter().map(|i| i.name.clone()).collect();
        for required in crate::meta::EXPECTED_INPUTS {
            if !input_names.iter().any(|n| n == required) {
                bail!("ONNX graph missing required input `{required}`");
            }
        }
        let output_audio_index = session
            .outputs
            .iter()
            .position(|o| o.name == "audio")
            .context("ONNX graph missing output `audio`")?;
        let output_durations_index = session
            .outputs
            .iter()
            .position(|o| o.name == "durations")
            .context("ONNX graph missing output `durations`")?;

        Ok(Self {
            _env: env,
            session,
            meta,
            input_names,
            output_audio_index,
            output_durations_index,
            intra_threads: threads,
        })
    }

    pub fn intra_threads(&self) -> i16 {
        self.intra_threads
    }

    pub fn synthesize(&self, req: &SynthRequest) -> Result<SynthOutput> {
        let tokens_len = req.tokens.len();
        if tokens_len == 0 {
            bail!("empty tokens");
        }
        if req.stress.len() != tokens_len {
            bail!(
                "stress length {} does not match tokens length {tokens_len}",
                req.stress.len()
            );
        }
        if tokens_len > self.meta.max_tokens {
            bail!(
                "token count {tokens_len} exceeds model.json max_tokens={}",
                self.meta.max_tokens
            );
        }
        let voice_idx = self
            .meta
            .voice_index(&req.voice)
            .with_context(|| format!("unknown voice `{}`", req.voice))?;
        let speed_vec = req.speed.clone().into_vec(tokens_len)?;
        let style_weights: Array2<f32> = {
            let w = req.style.to_weights(&self.meta);
            if w.len() != self.meta.style_weights_len() {
                bail!(
                    "style_weights length {} != expected {}",
                    w.len(),
                    self.meta.style_weights_len()
                );
            }
            Array::from_shape_vec((1, w.len()), w)?
        };
        if !req.pitch_shift.is_finite() || !(-12.0..=12.0).contains(&req.pitch_shift) {
            bail!("pitch_shift must be within [-12, 12] semitones");
        }
        if !req.pitch_range.is_finite() || !(0.0..=4.0).contains(&req.pitch_range) {
            bail!("pitch_range must be within [0, 4]");
        }
        if !req.style_strength.is_finite() || !(0.0..=3.0).contains(&req.style_strength) {
            bail!("style_strength must be within [0, 3]");
        }

        let tokens_arr =
            CowArray::from(Array::from_shape_vec((1, tokens_len), req.tokens.clone())?).into_dyn();
        let stress_arr =
            CowArray::from(Array::from_shape_vec((1, tokens_len), req.stress.clone())?).into_dyn();
        let voice_arr = CowArray::from(Array::from_shape_vec(1, vec![voice_idx as i64])?).into_dyn();
        let style_arr = CowArray::from(Array::from_shape_vec(1, vec![0i64])?).into_dyn();
        let pitch_shift_arr =
            CowArray::from(Array::from_shape_vec(1, vec![req.pitch_shift])?).into_dyn();
        let pitch_range_arr =
            CowArray::from(Array::from_shape_vec(1, vec![req.pitch_range])?).into_dyn();
        let style_strength_arr =
            CowArray::from(Array::from_shape_vec(1, vec![req.style_strength])?).into_dyn();
        let speed_arr =
            CowArray::from(ArrayD::from_shape_vec(IxDyn(&[speed_vec.len()]), speed_vec)?);
        let weights_arr = CowArray::from(style_weights).into_dyn();

        let mut inputs: Vec<Value> = Vec::with_capacity(self.input_names.len());
        for name in &self.input_names {
            let value = match name.as_str() {
                "tokens" => Value::from_array(self.session.allocator(), &tokens_arr)?,
                "stress" => Value::from_array(self.session.allocator(), &stress_arr)?,
                "voice" => Value::from_array(self.session.allocator(), &voice_arr)?,
                "speed" => Value::from_array(self.session.allocator(), &speed_arr)?,
                "pitch_shift" => Value::from_array(self.session.allocator(), &pitch_shift_arr)?,
                "pitch_range" => Value::from_array(self.session.allocator(), &pitch_range_arr)?,
                "style" => Value::from_array(self.session.allocator(), &style_arr)?,
                "style_strength" => {
                    Value::from_array(self.session.allocator(), &style_strength_arr)?
                }
                "style_weights" => Value::from_array(self.session.allocator(), &weights_arr)?,
                other => bail!("unexpected ONNX input `{other}`"),
            };
            inputs.push(value);
        }
        let outputs = self.session.run(inputs).context("run liltts ONNX graph")?;
        let audio = outputs[self.output_audio_index]
            .try_extract::<f32>()
            .context("extract `audio` output")?
            .view()
            .iter()
            .copied()
            .collect::<Vec<f32>>();
        let durations = if let Ok(t) = outputs[self.output_durations_index].try_extract::<i64>() {
            t.view().iter().copied().collect::<Vec<i64>>()
        } else {
            let t = outputs[self.output_durations_index]
                .try_extract::<i32>()
                .context("extract `durations` output (i64 or i32)")?;
            t.view().iter().map(|&v| v as i64).collect::<Vec<i64>>()
        };
        let total_frames: i64 = durations.iter().sum();
        if total_frames as usize > self.meta.max_frames {
            bail!(
                "predicted {} frames exceeds model.json max_frames={}",
                total_frames,
                self.meta.max_frames
            );
        }
        Ok(SynthOutput { audio, durations })
    }
}
