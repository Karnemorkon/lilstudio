//! Порт `lilnormalizer/windowing.py` (MIT): ковзні вікна та склеювання спанів.

use fancy_regex::Regex;

pub const MAX_LEN: usize = 320;
pub const OVERLAP: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct Window {
    pub start: usize, // char offset
    pub end: usize,   // char offset (exclusive)
    pub core_lo: usize,
    pub core_hi: usize,
}

/// Замінити неперетинні `[s, e)` (char offsets) на `norm` справа наліво.
pub fn splice(text: &str, spans: &[(usize, usize, String)]) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    let mut ordered: Vec<(usize, usize, &str)> = spans
        .iter()
        .map(|(s, e, n)| (*s, *e, n.as_str()))
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0).reverse());
    for (s, e, norm) in ordered {
        if s > chars.len() || e > chars.len() || s > e {
            continue;
        }
        chars.splice(s..e, norm.chars());
    }
    chars.into_iter().collect()
}

pub fn plan_windows(text: &str, max_len: usize, overlap: usize) -> Vec<Window> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n <= max_len {
        return vec![Window { start: 0, end: n, core_lo: 0, core_hi: n }];
    }
    // Map byte offset -> char offset for regex matches.
    let mut byte_to_char = vec![0usize; text.len() + 1];
    let mut ci = 0usize;
    for (bi, ch) in text.char_indices() {
        for b in bi..bi + ch.len_utf8() {
            byte_to_char[b] = ci;
        }
        ci += 1;
    }
    byte_to_char[text.len()] = n;

    let re = Regex::new(r#"[.!?…]+["»)\]]*\s+"#).unwrap();
    let mut cut_set = std::collections::BTreeSet::new();
    cut_set.insert(0usize);
    cut_set.insert(n);
    for m in re.find_iter(text).flatten() {
        let end_char = byte_to_char[m.end()];
        cut_set.insert(end_char);
    }
    let cuts: Vec<usize> = cut_set.into_iter().collect();
    let mut wins = Vec::new();
    let mut a = 0usize;
    let half = overlap / 2;
    while a < n {
        let fits: Vec<usize> = cuts
            .iter()
            .copied()
            .filter(|&c| a < c && c <= a + max_len.saturating_sub(overlap))
            .collect();
        if let Some(&b) = fits.last() {
            wins.push(Window {
                start: a.saturating_sub(half),
                end: (b + half).min(n),
                core_lo: a,
                core_hi: b,
            });
            a = b;
            continue;
        }
        let b = cuts.iter().copied().find(|&c| c > a).unwrap_or(n);
        let mut pos = a;
        let mut lo = a;
        loop {
            let end = (pos + max_len).min(b);
            let hi = if end == b { b } else { end.saturating_sub(overlap / 2) };
            wins.push(Window { start: pos, end, core_lo: lo, core_hi: hi });
            if end == b {
                break;
            }
            let mut nxt = end.saturating_sub(overlap);
            for k in nxt..(nxt + overlap / 2).min(hi).min(chars.len()) {
                if chars[k].is_whitespace() {
                    nxt = k + 1;
                    break;
                }
            }
            pos = nxt;
            lo = hi;
        }
        a = b;
    }
    wins
}

pub fn merge_spans(mut spans: Vec<(usize, usize, String)>) -> Vec<(usize, usize, String)> {
    spans.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    let mut out: Vec<(usize, usize, String)> = Vec::new();
    for s in spans {
        if let Some(last) = out.last() {
            if s.0 < last.1 {
                continue;
            }
        }
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splice_replaces_right_to_left() {
        assert_eq!(
            splice("Сьогодні 12.05.2026.", &[(9, 19, "дванадцятого травня двадцять шостого року".into())]),
            "Сьогодні дванадцятого травня двадцять шостого року."
        );
    }

    #[test]
    fn windows_cover_text() {
        let text = "Перше речення. ".repeat(60);
        let wins = plan_windows(&text, MAX_LEN, OVERLAP);
        assert!(wins.len() > 1);
        assert_eq!(wins[0].core_lo, 0);
        assert_eq!(wins.last().unwrap().core_hi, text.chars().count());
    }
}
