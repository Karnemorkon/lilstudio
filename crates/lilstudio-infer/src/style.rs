//! Парсинг емоційного міксу та формування 13-елементного вектора `style_weights`.
//!
//! Формат: `"angry:0.9,whispers:0.6,sad:-0.3"` або українські аліаси.
//! Порядок ваг: `[0]` = нейтральна, `[1..=12]` = `model.json::styles` у фіксованому порядку.

use anyhow::{bail, Result};

use crate::meta::LilttsMeta;

pub const STYLE_ALIASES: &[(&str, &str)] = &[
    ("захват", "excited"),
    ("злість", "angry"),
    ("радість", "happy"),
    ("роздратування", "annoyed"),
    ("сум", "sad"),
    ("подив", "surprised"),
    ("задума", "thoughtful"),
    ("цікавість", "curious"),
    ("шепіт", "whispers"),
    ("крик", "shouting"),
    ("сарказм", "sarcastic"),
    ("сміх", "laughing"),
];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StyleMix {
    /// Ваги за індексом у `model.json::styles` (без нейтральної); діапазон [-1.0, +1.0].
    pub weights: Vec<(usize, f32)>,
}

impl StyleMix {
    pub fn neutral() -> Self {
        Self::default()
    }

    pub fn parse(spec: &str, meta: &LilttsMeta) -> Result<Self> {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("neutral") || spec == "нейтральна" {
            return Ok(Self::neutral());
        }
        let mut acc = vec![0.0f32; meta.styles.len()];
        for part in spec.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (key, value) = match part.split_once(':') {
                Some((k, v)) => (k.trim(), v.trim().parse::<f32>()?),
                None => (part, 1.0f32),
            };
            let canonical = canonical_style(key);
            let idx = meta
                .style_index(canonical)
                .with_context_style(|| format!("unknown style tag `{key}`"))?;
            if !(-1.0..=1.0).contains(&value) {
                bail!("style weight for `{key}` must be within [-1.0, +1.0], got {value}");
            }
            acc[idx] += value;
        }
        let weights = acc
            .into_iter()
            .enumerate()
            .filter_map(|(idx, w)| {
                let clamped = w.clamp(-1.0, 1.0);
                (clamped != 0.0).then_some((idx, clamped))
            })
            .collect();
        Ok(Self { weights })
    }

    /// Вектор довжиною `meta.styles.len() + 1` (індекс 0 = нейтральна).
    pub fn to_weights(&self, meta: &LilttsMeta) -> Vec<f32> {
        let mut vec = vec![0.0f32; meta.style_weights_len()];
        for (idx, weight) in &self.weights {
            if *idx < meta.styles.len() {
                vec[idx + 1] = vec[idx + 1].add_clamped(*weight);
            }
        }
        vec
    }
}

trait WithContextStyle<T> {
    fn with_context_style(self, msg: impl FnOnce() -> String) -> Result<T>;
}

impl<T> WithContextStyle<T> for Option<T> {
    fn with_context_style(self, msg: impl FnOnce() -> String) -> Result<T> {
        self.ok_or_else(|| anyhow::anyhow!(msg()))
    }
}

trait AddClamped {
    fn add_clamped(self, rhs: f32) -> f32;
}

impl AddClamped for f32 {
    fn add_clamped(self, rhs: f32) -> f32 {
        (self + rhs).clamp(-1.0, 1.0)
    }
}

pub fn canonical_style(name: &str) -> &str {
    let lower = name.trim().to_ascii_lowercase();
    STYLE_ALIASES
        .iter()
        .find(|(ua, _)| *ua == lower)
        .map(|(_, en)| *en)
        .unwrap_or(name.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> LilttsMeta {
        LilttsMeta::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/model.json"
        ))
        .unwrap()
    }

    #[test]
    fn neutral_weights_are_13_zeros() {
        let m = meta();
        assert_eq!(StyleMix::neutral().to_weights(&m), vec![0.0; 13]);
    }

    #[test]
    fn parses_english_and_ukrainian_aliases() {
        let m = meta();
        let mix = StyleMix::parse("злість:0.9,whispers:0.6,sad:-0.3", &m).unwrap();
        let w = mix.to_weights(&m);
        assert_eq!(w.len(), 13);
        assert_eq!(w[0], 0.0);
        assert_eq!(w[1 + 1], 0.9); // angry
        assert_eq!(w[1 + 8], 0.6); // whispers
        assert_eq!(w[1 + 4], -0.3); // sad
    }

    #[test]
    fn rejects_unknown_style_and_out_of_range() {
        let m = meta();
        assert!(StyleMix::parse("nonexistent:0.5", &m).is_err());
        assert!(StyleMix::parse("angry:1.5", &m).is_err());
    }
}
