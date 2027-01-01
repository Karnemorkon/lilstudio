//! Порт `lilnormalizer/vocab.py` (MIT): сирий Unicode-словник із UTF-8 byte fallback.

pub const PAD: i64 = 0;
pub const BOS: i64 = 1;
pub const EOS: i64 = 2;
pub const MASK: i64 = 3;
pub const N_BYTES: i64 = 256;
pub const BYTE0: i64 = 4;
pub const FIRST_CHAR: i64 = 260;

pub struct Vocab {
    chars: Vec<char>,
    char_to_id: std::collections::HashMap<char, i64>,
}

impl Vocab {
    pub fn new(chars: &str) -> Self {
        let chars: Vec<char> = chars.chars().collect();
        let char_to_id = chars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, FIRST_CHAR + i as i64))
            .collect();
        Self { chars, char_to_id }
    }

    /// Повернути (token_ids, char_offsets): для кожного токена індекс вихідного символу.
    pub fn encode(&self, text: &str) -> (Vec<i64>, Vec<usize>) {
        let mut ids = Vec::new();
        let mut offs = Vec::new();
        for (k, ch) in text.chars().enumerate() {
            match self.char_to_id.get(&ch) {
                Some(&tid) => {
                    ids.push(tid);
                    offs.push(k);
                }
                None => {
                    let mut buf = [0u8; 4];
                    for &b in ch.encode_utf8(&mut buf).as_bytes() {
                        ids.push(BYTE0 + b as i64);
                        offs.push(k);
                    }
                }
            }
        }
        (ids, offs)
    }

    pub fn decode(&self, ids: &[i64]) -> String {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        for &i in ids {
            if i == EOS {
                break;
            }
            if (BYTE0..FIRST_CHAR).contains(&i) {
                buf.push((i - BYTE0) as u8);
                continue;
            }
            if !buf.is_empty() {
                out.push_str(&String::from_utf8_lossy(&buf));
                buf.clear();
            }
            if i >= FIRST_CHAR {
                let idx = (i - FIRST_CHAR) as usize;
                if let Some(&c) = self.chars.get(idx) {
                    out.push(c);
                }
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        out
    }
}

/// [ts, te) у токенах -> [start, end) у символах, розширено до цілих символів.
pub fn token_span_to_chars(offs: &[usize], n_chars: usize, ts: usize, te: usize) -> (usize, usize) {
    let s = offs[ts];
    let e = offs[te - 1] + 1;
    (s, e.min(n_chars))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_byte_fallback() {
        let v = Vocab::new("абв");
        let (ids, offs) = v.encode("аб😀");
        assert_eq!(offs, vec![0, 1, 2, 2, 2, 2]);
        assert_eq!(v.decode(&ids), "аб😀");
    }
}
