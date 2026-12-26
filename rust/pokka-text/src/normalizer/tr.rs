//! Turkish (tr) text normalizer.
//! Handles Turkish prefix percentages (`%50` -> `yüzde elli`) as well as postfix `50%`,
//! TL/₺ currencies, times, temperatures, units, and superscript powers.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_superscript_powers,
    normalize_unicode_minus, prev_char, replace_bounded, split_euro_num, strip_dot_space_seps,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const TR_ONES: [&str; 10] = [
    "sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz",
];
const TR_TENS: [&str; 10] = [
    "", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan",
];

fn tr_under_1000(n: i128) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let h = (n / 100) as usize;
    let t = ((n % 100) / 10) as usize;
    let u = (n % 10) as usize;
    if h > 0 {
        if h > 1 {
            parts.push(TR_ONES[h]);
        }
        parts.push("yüz");
    }
    if t > 0 {
        parts.push(TR_TENS[t]);
    }
    if u > 0 || parts.is_empty() {
        parts.push(TR_ONES[u]);
    }
    parts.join(" ")
}

pub fn tr_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("eksi {}", tr_int_to_words(-n));
    }
    if n == 0 {
        return "sıfır".to_string();
    }
    if n >= 1_000_000_000_000 {
        return digits_to_words(&n.to_string(), &TR_ONES, " ");
    }
    let scales: &[(i128, &str, bool)] = &[
        (1_000_000_000, "milyar", true),
        (1_000_000, "milyon", true),
        (1_000, "bin", false),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label, keep_one) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            if q == 1 && !keep_one {
                parts.push(label.to_string());
            } else {
                parts.push(format!("{} {label}", tr_under_1000(q)));
            }
        }
    }
    if rem > 0 {
        parts.push(tr_under_1000(rem));
    }
    parts.join(" ")
}

pub fn tr_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "sıfır".to_string()
    } else {
        tr_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            tr_int_to_words(fp.parse().unwrap_or(0))
        } else {
            digits_to_words(&fp, &TR_ONES, " ")
        };
        format!("{head} virgül {tail}")
    } else {
        head
    };
    if neg {
        format!("eksi {val}")
    } else {
        val
    }
}

struct TrRes {
    re_time: Regex,
    re_pct_pre: Regex,
    re_pct_post: Regex,
    re_currency_post: Regex,
    re_currency_pre: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn tr_res() -> &'static TrRes {
    static R: OnceLock<TrRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:\.\d{3})+|\d+)";
        TrRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_pct_pre: Regex::new(&format!(r"%\s*(-?{ip}(?:[,.]\d+)?)")).unwrap(),
            re_pct_post: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_currency_post: Regex::new(&format!(r"(-?{ip})(?:,(\d{{1,2}}))?\s*(₺|TL|€|\$|£)"))
                .unwrap(),
            re_currency_pre: Regex::new(&format!(r"(₺|\$|€|£)\s*(-?{ip})(?:[,.](\d{{1,2}}))?"))
                .unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(km/h|°C|℃|°F|°|m²|m³|km|kg|mg|ml|cm|mm|GB|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

fn tr_currency(sym: &str, neg: bool, int_raw: &str, frac_opt: Option<&str>) -> String {
    let n: i128 = strip_dot_space_seps(int_raw).parse().unwrap_or(0);
    let pref = if neg { "eksi " } else { "" };
    let (u, sub) = match sym {
        "₺" | "TL" => ("lira", "kuruş"),
        "$" => ("dolar", "sent"),
        "€" => ("avro", "sent"),
        _ => ("sterlin", "peni"),
    };
    if let Some(fp) = frac_opt {
        let cents: i128 = if fp.len() == 1 {
            fp.parse::<i128>().unwrap_or(0) * 10
        } else {
            fp.parse().unwrap_or(0)
        };
        if cents > 0 {
            if n == 0 {
                return format!("{pref}{} {sub}", tr_int_to_words(cents));
            }
            return format!(
                "{pref}{} {u} {} {sub}",
                tr_int_to_words(n),
                tr_int_to_words(cents)
            );
        }
    }
    format!("{pref}{} {u}", tr_int_to_words(n))
}

pub fn normalize_tr(text: &str) -> String {
    let r = tr_res();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = tr_decimal_to_words(base);
        if neg {
            format!("{b} üzeri eksi {}", tr_int_to_words(exp))
        } else {
            format!("{b} üzeri {}", tr_int_to_words(exp))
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
                    tr_int_to_words(hh)
                } else {
                    format!("{} {}", tr_int_to_words(hh), tr_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    // Turkish percentages: both `%50` and `50%` -> `yüzde elli`
    let s = r
        .re_pct_pre
        .replace_all(&s, |c: &Captures| {
            format!("yüzde {}", tr_decimal_to_words(&c[1]))
        })
        .into_owned();
    let s = r
        .re_pct_post
        .replace_all(&s, |c: &Captures| {
            format!("yüzde {}", tr_decimal_to_words(&c[1]))
        })
        .into_owned();

    let s = replace_bounded(
        &r.re_currency_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            tr_currency(
                &c[3],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(2).map(|m| m.as_str()),
            )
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
            tr_currency(
                &c[1],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(3).map(|m| m.as_str()),
            )
        },
    );

    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => "kilometre bölü saat",
                "°C" | "℃" => "derece",
                "°F" => "derece Fahrenhayt",
                "°" => "derece",
                "m²" => "metrekare",
                "m³" => "metreküp",
                "km" => "kilometre",
                "kg" => "kilogram",
                "mg" => "miligram",
                "ml" => "mililitre",
                "cm" => "santimetre",
                "mm" => "milimetre",
                "GB" => "gigabayt",
                "MB" => "megabayt",
                other => other,
            };
            format!("{} {u}", tr_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| tr_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
