//! Rule-based українська вербалізація чисел (без Python/num2words у рантаймі).
//!
//! Підтримує кардинальні та порядкові числа з родом/відмінком.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gender {
    Masculine,
    Feminine,
    Neuter,
    Plural,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Case {
    Nominative,
    Genitive,
    Dative,
    Accusative,
    Instrumental,
    Locative,
}

const UNITS_M: [&str; 10] = [
    "нуль", "один", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять",
];
const UNITS_F: [&str; 10] = [
    "нуль", "одна", "дві", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять",
];
const UNITS_N: [&str; 10] = [
    "нуль", "одне", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять",
];
const TEENS: [&str; 10] = [
    "десять",
    "одинадцять",
    "дванадцять",
    "тринадцять",
    "чотирнадцять",
    "п'ятнадцять",
    "шістнадцять",
    "сімнадцять",
    "вісімнадцять",
    "дев'ятнадцять",
];
const TENS: [&str; 10] = [
    "", "", "двадцять", "тридцять", "сорок", "п'ятдесят", "шістдесят", "сімдесят", "вісімдесят",
    "дев'яносто",
];
const HUNDREDS: [&str; 10] = [
    "", "сто", "двісті", "триста", "чотириста", "п'ятсот", "шістсот", "сімсот", "вісімсот",
    "дев'ятсот",
];

const ORD_M: [&str; 20] = [
    "нульовий", "перший", "другий", "третій", "четвертий", "п'ятий", "шостий", "сьомий",
    "восьмий", "дев'ятий", "десятий", "одинадцятий", "дванадцятий", "тринадцятий",
    "чотирнадцятий", "п'ятнадцятий", "шістнадцятий", "сімнадцятий", "вісімнадцятий",
    "дев'ятнадцятий",
];
const ORD_F: [&str; 20] = [
    "нульова", "перша", "друга", "третя", "четверта", "п'ята", "шоста", "сьома", "восьма",
    "дев'ята", "десята", "одинадцята", "дванадцята", "тринадцята", "чотирнадцята",
    "п'ятнадцята", "шістнадцята", "сімнадцята", "вісімнадцята", "дев'ятнадцята",
];
const ORD_N: [&str; 20] = [
    "нульове", "перше", "друге", "третє", "четверте", "п'яте", "шосте", "сьоме", "восьме",
    "дев'яте", "десяте", "одинадцяте", "дванадцяте", "тринадцяте", "чотирнадцяте",
    "п'ятнадцяте", "шістнадцяте", "сімнадцяте", "вісімнадцяте", "дев'ятнадцяте",
];
const ORD_TENS: [&str; 10] = [
    "", "", "двадцятий", "тридцятий", "сороковий", "п'ятдесятий", "шістдесятий", "сімдесятий",
    "вісімдесятий", "дев'яностий",
];
const ORD_HUNDREDS: [&str; 10] = [
    "", "сотий", "двохсотий", "трохсотий", "чотирьохсотий", "п'ятисотий", "шестисотий",
    "семисотий", "восьмисотий", "дев'ятисотий",
];

fn unit_word(digit: u64, gender: Gender, case: Case) -> &'static str {
    match (digit, case) {
        (1, Case::Nominative | Case::Accusative) => match gender {
            Gender::Masculine => "один",
            Gender::Feminine => "одна",
            Gender::Neuter => "одне",
            Gender::Plural => "одні",
        },
        (1, Case::Genitive) => match gender {
            Gender::Feminine => "однієї",
            _ => "одного",
        },
        (1, Case::Dative) => match gender {
            Gender::Feminine => "одній",
            Gender::Masculine | Gender::Neuter => "одному",
            Gender::Plural => "одним",
        },
        (1, Case::Instrumental) => match gender {
            Gender::Feminine => "однією",
            Gender::Plural => "одними",
            _ => "одним",
        },
        (1, Case::Locative) => match gender {
            Gender::Feminine => "одній",
            Gender::Masculine | Gender::Neuter => "одному",
            Gender::Plural => "одних",
        },
        (2 | 3 | 4, Case::Genitive | Case::Dative | Case::Locative | Case::Instrumental) => {
            match digit {
                2 => "двох",
                3 => "трьох",
                _ => "чотирьох",
            }
        }
        _ => match gender {
            Gender::Feminine => UNITS_F[digit as usize],
            Gender::Neuter => UNITS_N[digit as usize],
            _ => UNITS_M[digit as usize],
        },
    }
}

fn scale_word(scale: usize, last_digit: u64, case: Case) -> &'static str {
    match scale {
        1 => match (last_digit, case) {
            (1, Case::Nominative | Case::Accusative) => "тисяча",
            (1, Case::Genitive | Case::Dative | Case::Locative) => "тисячі",
            (1, Case::Instrumental) => "тисячею",
            (2 | 3 | 4, Case::Nominative | Case::Accusative) => "тисячі",
            _ => "тисяч",
        },
        2 => match (last_digit, case) {
            (1, Case::Nominative | Case::Accusative) => "мільйон",
            (1, Case::Genitive) => "мільйона",
            (2 | 3 | 4, Case::Nominative | Case::Accusative) => "мільйони",
            _ => "мільйонів",
        },
        _ => match (last_digit, case) {
            (1, Case::Nominative | Case::Accusative) => "мільярд",
            (1, Case::Genitive) => "мільярда",
            (2 | 3 | 4, Case::Nominative | Case::Accusative) => "мільярди",
            _ => "мільярдів",
        },
    }
}

/// Кардинальне число словами.
pub fn cardinal(n: u64, gender: Gender, case: Case) -> String {
    if n == 0 {
        return match case {
            Case::Genitive => "нуля".into(),
            Case::Dative => "нулю".into(),
            Case::Instrumental => "нулем".into(),
            Case::Locative => "нулі".into(),
            _ => "нуль".into(),
        };
    }
    if n >= 1_000_000_000_000 {
        // За межею — безпечний фолбек по триплетах.
        return n.to_string();
    }
    let mut out: Vec<String> = Vec::new();
    let scales: [(u64, usize); 4] = [
        (1_000_000_000, 3),
        (1_000_000, 2),
        (1_000, 1),
        (1, 0),
    ];
    for (div, scale) in scales {
        let part = (n / div) % 1000;
        if part == 0 {
            continue;
        }
        let part_gender = if scale == 0 {
            gender
        } else if scale == 1 {
            Gender::Feminine // тисяча -> дві тисячі
        } else {
            Gender::Masculine
        };
        let part_case = if scale == 0 { case } else { Case::Nominative };
        out.push(three_digits(part, part_gender, part_case));
        if scale > 0 {
            out.push(scale_word(scale, part % 10, case).to_string());
        }
    }
    out.join(" ")
}

fn three_digits(n: u64, gender: Gender, case: Case) -> String {
    let mut parts = Vec::new();
    let h = (n / 100) as usize;
    let tens = (n % 100) as usize;
    if h > 0 {
        parts.push(HUNDREDS[h].to_string());
    }
    if tens >= 10 && tens < 20 {
        parts.push(TEENS[tens - 10].to_string());
    } else {
        let t = tens / 10;
        let u = tens % 10;
        if t >= 2 {
            parts.push(TENS[t].to_string());
        }
        if u > 0 {
            parts.push(unit_word(u as u64, gender, case).to_string());
        }
    }
    parts.join(" ")
}

/// Порядкове число словами (номінатив, чоловічий/жіночий/середній/множина).
/// Відповідає `num2words(n, lang="uk", to="ordinal")`: останній розряд — порядковий,
/// старші розряди — кардинальні; точні ступені тисячі — «тисячний» тощо.
pub fn ordinal(n: u64, gender: Gender) -> String {
    if n == 0 {
        return match gender {
            Gender::Feminine => "нульова".into(),
            Gender::Neuter => "нульове".into(),
            Gender::Plural => "нульові".into(),
            _ => "нульовий".into(),
        };
    }
    if n >= 1_000_000_000 {
        return n.to_string();
    }
    if n == 1_000 || n == 1_000_000 || n == 1_000_000_000 {
        return match n {
            1_000 => "тисячний",
            1_000_000 => "мільйонний",
            _ => "мільярдний",
        }
        .into();
    }
    if n < 1000 {
        return ordinal_three(n, gender);
    }
    let scales: [(u64, usize); 4] = [
        (1_000_000_000, 3),
        (1_000_000, 2),
        (1_000, 1),
        (1, 0),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut last_nonzero = 0;
    for (div, scale) in scales {
        if (n / div) % 1000 != 0 {
            last_nonzero = scale; // найнижчий ненульовий розряд
        }
    }
    for (div, scale) in scales {
        let part = (n / div) % 1000;
        if part == 0 {
            continue;
        }
        if scale == last_nonzero {
            if scale > 0 {
                parts.push(cardinal(part, if scale == 1 { Gender::Feminine } else { Gender::Masculine }, Case::Nominative));
                parts.push(scale_word(scale, part % 10, Case::Nominative).to_string());
            } else {
                parts.push(ordinal_three(part, gender));
            }
        } else {
            parts.push(cardinal(
                part * div,
                if scale == 1 { Gender::Feminine } else { Gender::Masculine },
                Case::Nominative,
            ));
        }
    }
    parts.join(" ")
}

fn ordinal_three(n: u64, gender: Gender) -> String {
    let h = (n / 100) as usize;
    let rest = (n % 100) as usize;
    if h > 0 {
        let mut head = ORD_HUNDREDS[h].to_string();
        if gender == Gender::Feminine && h == 1 {
            head = "сота".into();
        } else if gender == Gender::Neuter && h == 1 {
            head = "соте".into();
        }
        if rest == 0 {
            return head;
        }
        return format!("{head} {}", ordinal_under_100(rest, gender));
    }
    ordinal_under_100(rest, gender)
}

fn ordinal_under_100(n: usize, gender: Gender) -> String {
    if n < 20 {
        let s = match gender {
            Gender::Feminine => ORD_F[n],
            Gender::Neuter => ORD_N[n],
            Gender::Plural => ORD_M[n].trim_end_matches('й'),
            _ => ORD_M[n],
        };
        return s.to_string();
    }
    let t = n / 10;
    let u = n % 10;
    if u == 0 {
        let base = ORD_TENS[t];
        return match gender {
            Gender::Feminine => format!("{}а", base.trim_end_matches('й')),
            Gender::Neuter => format!("{}е", base.trim_end_matches('й')),
            Gender::Plural => format!("{}і", base.trim_end_matches('й')),
            _ => base.to_string(),
        };
    }
    let unit = match gender {
        Gender::Feminine => ORD_F[u],
        Gender::Neuter => ORD_N[u],
        Gender::Plural => ORD_M[u].trim_end_matches('й'),
        _ => ORD_M[u],
    };
    format!("{} {}", TENS[t], unit)
}

/// Порядкове число у заданому відмінку/роді (відповідник `liltts.ukrainian._ordinal`).
pub fn ordinal_in_case(n: u64, case: Case, gender: Gender) -> String {
    let nom = ordinal(n, Gender::Masculine);
    let Some((prefix, last)) = nom.rsplit_once(' ') else {
        return nom;
    };
    let (stem, soft) = if last.ends_with("ій") {
        (&last[..last.len() - 4], true)
    } else if last.ends_with("ий") {
        (&last[..last.len() - 4], false)
    } else {
        return ordinal(n, gender);
    };
    let hard = match (case, gender) {
        (Case::Nominative, Gender::Masculine) => "ий",
        (Case::Genitive, Gender::Masculine) => "ого",
        (Case::Dative, Gender::Masculine) => "ому",
        (Case::Accusative, Gender::Masculine) => "ий",
        (Case::Instrumental, Gender::Masculine) => "им",
        (Case::Locative, Gender::Masculine) => "ому",
        (Case::Nominative, Gender::Feminine) => "а",
        (Case::Genitive, Gender::Feminine) => "ої",
        (Case::Dative, Gender::Feminine) => "ій",
        (Case::Accusative, Gender::Feminine) => "у",
        (Case::Instrumental, Gender::Feminine) => "ою",
        (Case::Locative, Gender::Feminine) => "ій",
        (Case::Nominative, Gender::Neuter) => "е",
        (Case::Genitive, Gender::Neuter) => "ого",
        (Case::Dative, Gender::Neuter) => "ому",
        (Case::Accusative, Gender::Neuter) => "е",
        (Case::Instrumental, Gender::Neuter) => "им",
        (Case::Locative, Gender::Neuter) => "ому",
        (Case::Nominative, Gender::Plural) => "і",
        (Case::Genitive, Gender::Plural) => "их",
        (Case::Instrumental, Gender::Plural) => "ими",
        (Case::Dative | Case::Accusative | Case::Locative, Gender::Plural) => "их",
    };
    let ending = if soft {
        match hard {
            "ий" => "ій",
            "ого" => "ього",
            "ому" => "ьому",
            "им" => "ім",
            "а" => "я",
            "ої" => "ьої",
            "у" => "ю",
            "ою" => "ьою",
            "е" => "є",
            "их" => "іх",
            "ими" => "іми",
            other => other,
        }
    } else {
        hard
    };
    format!("{prefix} {stem}{ending}")
}

/// Українська форма множини для лічильних конструкцій: 0 = 1, 1 = 2–4, 2 = 5+.
pub fn plural_form(n: u64) -> usize {
    let last2 = (n % 100) as u32;
    if (11..=14).contains(&last2) {
        return 2;
    }
    match n % 10 {
        1 => 0,
        2 | 3 | 4 => 1,
        _ => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_cardinals() {
        assert_eq!(cardinal(0, Gender::Masculine, Case::Nominative), "нуль");
        assert_eq!(cardinal(1, Gender::Masculine, Case::Nominative), "один");
        assert_eq!(cardinal(1, Gender::Feminine, Case::Nominative), "одна");
        assert_eq!(cardinal(21, Gender::Masculine, Case::Nominative), "двадцять один");
        assert_eq!(cardinal(105, Gender::Masculine, Case::Nominative), "сто п'ять");
        assert_eq!(cardinal(2026, Gender::Masculine, Case::Nominative), "дві тисячі двадцять шість");
    }

    #[test]
    fn basic_ordinals() {
        assert_eq!(ordinal(1, Gender::Masculine), "перший");
        assert_eq!(ordinal(1, Gender::Feminine), "перша");
        assert_eq!(ordinal(22, Gender::Masculine), "двадцять другий");
        assert_eq!(ordinal(2026, Gender::Masculine), "дві тисячі двадцять шостий");
        assert_eq!(ordinal(1000, Gender::Masculine), "тисячний");
    }
}
