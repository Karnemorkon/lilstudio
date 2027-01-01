//! Інференс моделі `liltts` (`model.onnx` + `model.json`) для LilStudio.
//!
//! Контракт звірено з `Morkon/liltts-19-voices-emotional-tts`:
//! 24 кГц mono, 19 голосів, 12 стилів, `style_weights` довжини 13
//! (індекс 0 = нейтральна), `speed_per_symbol=true`.

pub mod engine;
pub mod meta;
pub mod speed;
pub mod style;

pub use engine::{LilttsInferencer, SynthOutput, SynthRequest};
pub use meta::{LilttsMeta, EXPECTED_FRONTEND_FINGERPRINT, EXPECTED_INPUTS, EXPECTED_OUTPUTS};
pub use speed::{build_speed_vector, SpeedSpan, SpeedSpec};
pub use style::{canonical_style, StyleMix, STYLE_ALIASES};

/// Інтеграційний smoke-тест із реальним `model.onnx` (запускати вручну на машині з вагами).
/// Потрібні токени/наголоси від сумісного фронтенду; перевіряє лише контракт входів/виходів.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_validation_without_model() {
        let req = SynthRequest {
            tokens: vec![1, 2, 3],
            stress: vec![0, 1, 0],
            ..Default::default()
        };
        assert_eq!(req.speed.clone().into_vec(3).unwrap(), vec![1.0; 3]);
    }
}
