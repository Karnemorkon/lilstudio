//! Побудова покадрового/посимвольного вектора швидкості для `speed_per_symbol: true`.

use anyhow::{bail, Result};

/// Інтервал застосування множника швидкості (у індексах токенів, напіввідкритий).
#[derive(Debug, Clone)]
pub struct SpeedSpan {
    pub start: usize,
    pub end: usize,
    pub factor: f32,
}

/// Специфікація швидкості для одного виклику моделі.
#[derive(Debug, Clone)]
pub enum SpeedSpec {
    /// Один скаляр на всю репліку.
    Uniform(f32),
    /// Вектор довжини `token_count` (покадрова/посимвольна швидкість).
    PerToken(Vec<f32>),
}

impl SpeedSpec {
    pub fn validate(&self, token_count: usize) -> Result<()> {
        let check = |v: f32| {
            if !v.is_finite() || !(0.25..=4.0).contains(&v) {
                bail!("speed factor must be finite and within [0.25, 4.0], got {v}");
            }
            Ok(())
        };
        match self {
            Self::Uniform(v) => check(*v),
            Self::PerToken(vec) => {
                if vec.len() != token_count {
                    bail!(
                        "per-token speed vector length {} does not match token count {token_count}",
                        vec.len()
                    );
                }
                for v in vec {
                    check(*v)?;
                }
                Ok(())
            }
        }
    }

    pub fn into_vec(self, token_count: usize) -> Result<Vec<f32>> {
        self.validate(token_count)?;
        Ok(match self {
            Self::Uniform(v) => vec![v; token_count],
            Self::PerToken(vec) => vec,
        })
    }
}

/// Побудувати вектор швидкості з базового значення та спанів розмітки `[speed=...]`.
/// Вкладені спани множаться (відповідно до поведінки `liltts`).
pub fn build_speed_vector(
    token_count: usize,
    base_speed: f32,
    spans: &[SpeedSpan],
) -> Result<Vec<f32>> {
    let mut vec = vec![base_speed; token_count];
    for span in spans {
        if span.end > token_count || span.start > span.end {
            bail!(
                "invalid speed span {}..{} for token_count {token_count}",
                span.start,
                span.end
            );
        }
        if !span.factor.is_finite() || !(0.25..=4.0).contains(&span.factor) {
            bail!("speed factor must be within [0.25, 4.0], got {}", span.factor);
        }
        for value in &mut vec[span.start..span.end] {
            *value *= span.factor;
        }
    }
    SpeedSpec::PerToken(vec.clone()).validate(token_count)?;
    Ok(vec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_speed() {
        assert_eq!(SpeedSpec::Uniform(1.1).into_vec(3).unwrap(), vec![1.1; 3]);
        assert!(SpeedSpec::Uniform(0.0).into_vec(3).is_err());
    }

    #[test]
    fn nested_spans_multiply() {
        let v = build_speed_vector(
            6,
            1.0,
            &[
                SpeedSpan { start: 2, end: 5, factor: 0.7 },
                SpeedSpan { start: 3, end: 4, factor: 0.5 },
            ],
        )
        .unwrap();
        assert_eq!(v, vec![1.0, 1.0, 0.7, 0.35, 0.7, 1.0]);
    }

    #[test]
    fn rejects_out_of_bounds_span() {
        assert!(build_speed_vector(3, 1.0, &[SpeedSpan { start: 1, end: 5, factor: 0.8 }]).is_err());
    }
}
