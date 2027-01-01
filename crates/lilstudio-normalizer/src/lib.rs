//! Вербалізація тексту `lilnormalizer-uk` v11 (ONNX Runtime Mobile-сумісні графи).

pub mod onnx;
pub mod vocab;
pub mod windowing;

pub use onnx::OnnxNormalizer;
