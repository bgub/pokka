//! Dutch (nl) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_superscript_powers,
    normalize_unicode_minus, prev_char, replace_bounded, split_euro_num, strip_dot_space_seps,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const NL_ONES: [&str; 20] = [
    "nul",
    "een",
    "twee",
    "drie",
    "vier",
    "vijf",
    "zes",
    "zeven",
    "acht",
    "negen",
    "tien",
    "elf",
    "twaalf",
    "dertien",
    "veertien",
    "vijftien",
    "zestien",
    "zeventien",
    "achttien",
    "negentien",
];
const NL_TENS: [&str; 10] = [
    "", "tien", "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig",
    "negentig",
];

fn nl_under_1000(n: i128) -> String {
    if n < 20 {
        return NL_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = ((n / 10) as usize, (n % 10) as usize);
        if r == 0 {
            return NL_TENS[q].to_string();
        }
        let conj = if matches!(r, 2 | 3) { "ën" } else { "en" };
        return format!("{}{conj}{}", NL_ONES[r], NL_TENS[q]);
    }
    let (h, rem) = ((n / 100) as usize, n % 100);
    let head = if h == 1 {
        "honderd".to_string()
    } else {
        format!("{}honderd", NL_ONES[h])
    };
    if rem == 0 {
        head
    } else {
        format!("{head}{}", nl_under_1000(rem))
    }
}

pub fn nl_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("min {}", nl_int_to_words(-n));
    }
    if n < 1000 {
        return nl_under_1000(n);
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "duizend".to_string()
        } else {
            format!("{}duizend", nl_under_1000(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", nl_under_1000(r))
        };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = format!("{} miljoen", nl_int_to_words(q));
        return if r == 0 {
            head
        } else {
            format!("{head} {}", nl_int_to_words(r))
        };
    }
    if n < 1_000_000_000_000 {
        let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
        let head = format!("{} miljard", nl_int_to_words(q));
        return if r == 0 {
            head
        } else {
            format!("{head} {}", nl_int_to_words(r))
        };
    }
    digits_to_words(&n.to_string(), &NL_ONES[..10], " ")
}

pub fn nl_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "nul".to_string()
    } else {
        nl_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            nl_int_to_words(fp.parse().unwrap_or(0))
        } else {
            digits_to_words(&fp, &NL_ONES[..10], " ")
        };
        format!("{head} komma {tail}")
    } else {
        head
    };
    if neg {
        format!("min {val}")
    } else {
        val
    }
}

struct NlRes {
    re_time: Regex,
    re_currency_pre: Regex,
    re_currency_post: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn nl_res() -> &'static NlRes {
    static R: OnceLock<NlRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:[.\u{00A0}\u{202F}]\d{3})+|\d+)";
        NlRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_currency_pre: Regex::new(&format!(r"(€|\$|£)\s*(-?{ip})(?:,(\d{{1,2}}))?")).unwrap(),
            re_currency_post: Regex::new(&format!(r"(-?{ip})(?:,(\d{{1,2}}))?\s*(€|\$|£)"))
                .unwrap(),
            re_pct: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(km/h|°C|℃|°F|°|m²|m³|km|kg|mg|ml|cm|mm|GB|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

fn nl_currency(sym: &str, neg: bool, int_raw: &str, frac_opt: Option<&str>) -> String {
    let n: i128 = strip_dot_space_seps(int_raw).parse().unwrap_or(0);
    let pref = if neg { "min " } else { "" };
    let unit = match sym {
        "€" => "euro",
        "$" => "dollar",
        _ => "pond",
    };
    if let Some(fp) = frac_opt {
        let cents: i128 = if fp.len() == 1 {
            fp.parse::<i128>().unwrap_or(0) * 10
        } else {
            fp.parse().unwrap_or(0)
        };
        if cents > 0 {
            if n == 0 {
                return format!("{pref}{} cent", nl_int_to_words(cents));
            }
            return format!(
                "{pref}{} {unit} {}",
                nl_int_to_words(n),
                nl_int_to_words(cents)
            );
        }
    }
    format!("{pref}{} {unit}", nl_int_to_words(n))
}

pub fn normalize_nl(text: &str) -> String {
    let r = nl_res();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = nl_decimal_to_words(base);
        if neg {
            format!("{b} tot de macht min {}", nl_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} kwadraat")
        } else {
            format!("{b} tot de macht {}", nl_int_to_words(exp))
        }
    });

    let s = replace_bounded(
        &r.re_time,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == ':')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == ':')
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(99);
            let mm: i128 = c[2].parse().unwrap_or(99);
            if (0..=23).contains(&hh) && (0..=59).contains(&mm) {
                if mm == 0 {
                    format!("{} uur", nl_int_to_words(hh))
                } else {
                    format!("{} uur {}", nl_int_to_words(hh), nl_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let raw = &c[2];
            nl_currency(
                &c[1],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(3).map(|m| m.as_str()),
            )
        },
    );
    let s = replace_bounded(
        &r.re_currency_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            nl_currency(
                &c[3],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(2).map(|m| m.as_str()),
            )
        },
    );

    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} procent", nl_decimal_to_words(&c[1]))
        })
        .into_owned();

    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => "kilometer per uur",
                "°C" | "℃" => "graden Celsius",
                "°F" => "graden Fahrenheit",
                "°" => "graden",
                "m²" => "vierkante meter",
                "m³" => "kubieke meter",
                "km" => "kilometer",
                "kg" => "kilogram",
                "mg" => "milligram",
                "ml" => "milliliter",
                "cm" => "centimeter",
                "mm" => "millimeter",
                "GB" => "gigabyte",
                "MB" => "megabyte",
                other => other,
            };
            format!("{} {u}", nl_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| nl_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
