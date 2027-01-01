//! Український текстовий фронтенд LilStudio (без Python у рантаймі).
//!
//! Контракт сумісності: `liltts.ukrainian` + `liltts.text` (Apache-2.0),
//! `frontend_fingerprint = 329a4ba0f66126f2f670b11c5da1e8a9d40589bb47d7dff99c4b2b51d43ab8f9`.

pub mod frontend;
pub mod g2p;
pub mod normalize;
pub mod numbers;
pub mod stress_dict;

pub use frontend::{strip_unsupported_markup, AutoStress, Frontend, Prepared, Segment};
pub use g2p::{phonemize, symbol_id_map, symbols, Phonemes};
pub use normalize::{normalize, normalize_with, Lexicon};
pub use stress_dict::{apply_manual_marks, StressUser, STRESS};
