//! Бізнес-логіка проєктів та черги генерації (Rust-only).

pub mod jobs;
pub mod model;
pub mod projects;
pub mod takes;

pub fn crate_name() -> &'static str {
    "speech-core"
}

#[cfg(test)]
mod tests {
    #[test]
    fn smoke() {
        assert_eq!(super::crate_name(), "speech-core");
    }
}
