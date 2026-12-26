//! Swedish (sv) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_superscript_powers,
    normalize_unicode_minus, prev_char, replace_bounded, split_euro_num, strip_space_seps,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const SV_ONES: [&str; 20] = [
    "noll", "ett", "två", "tre", "fyra", "fem", "sex", "sju", "åtta", "nio", "tio", "elva", "tolv",
    "tretton", "fjorton", "femton", "sexton", "sjutton", "arton", "nitton",
];
const SV_TENS: [&str; 10] = [
    "", "tio", "tjugo", "trettio", "fyrtio", "femtio", "sextio", "sjuttio", "åttio", "nittio",
];

fn sv_under_1000(n: i128) -> String {
    if n < 20 {
        return SV_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = ((n / 10) as usize, (n % 10) as usize);
        return if r == 0 {
            SV_TENS[q].to_string()
        } else {
            format!("{}{}", SV_TENS[q], SV_ONES[r])
        };
    }
    let (h, rem) = ((n / 100) as usize, n % 100);
    let head = if h == 1 {
        "ett hundra".to_string()
    } else {
        format!("{} hundra", SV_ONES[h])
    };
    if rem == 0 {
        head
    } else {
        format!("{head} {}", sv_under_1000(rem))
    }
}

pub fn sv_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("minus {}", sv_int_to_words(-n));
    }
    if n < 1000 {
        return sv_under_1000(n);
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "ett tusen".to_string()
        } else {
            format!("{} tusen", sv_under_1000(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", sv_under_1000(r))
        };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = if q == 1 {
            "en miljon".to_string()
        } else {
            format!("{} miljoner", sv_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", sv_int_to_words(r))
        };
    }
    if n < 1_000_000_000_000 {
        let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
        let head = if q == 1 {
            "en miljard".to_string()
        } else {
            format!("{} miljarder", sv_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", sv_int_to_words(r))
        };
    }
    digits_to_words(&n.to_string(), &SV_ONES[..10], " ")
}

pub fn sv_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "noll".to_string()
    } else {
        sv_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            sv_int_to_words(fp.parse().unwrap_or(0))
        } else {
            digits_to_words(&fp, &SV_ONES[..10], " ")
        };
        format!("{head} komma {tail}")
    } else {
        head
    };
    if neg {
        format!("minus {val}")
    } else {
        val
    }
}

struct SvRes {
    re_time: Regex,
    re_kr_post: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn sv_res() -> &'static SvRes {
    static R: OnceLock<SvRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:[\u{00A0}\u{202F} ]\d{3})+|\d+)";
        SvRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_kr_post: Regex::new(&format!(r"(-?{ip})(?:,(\d{{1,2}}))?\s*(?:kr|SEK)\b")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(€|\$|£)\s*(-?{ip}(?:[,.]\d+)?)")).unwrap(),
            re_pct: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(km/h|°C|℃|°F|°|m²|m³|km|kg|mg|ml|cm|mm|GB|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

pub fn normalize_sv(text: &str) -> String {
    let r = sv_res();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = sv_decimal_to_words(base);
        if neg {
            format!("{b} upphöjt till minus {}", sv_int_to_words(exp))
        } else {
            format!("{b} upphöjt till {}", sv_int_to_words(exp))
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
                    sv_int_to_words(hh)
                } else {
                    format!("{} {}", sv_int_to_words(hh), sv_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    let s = replace_bounded(
        &r.re_kr_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let n: i128 = strip_space_seps(&c[1]).parse().unwrap_or(0);
            let u = if n.abs() == 1 { "krona" } else { "kronor" };
            let nw = if n == 1 {
                "en".to_string()
            } else {
                sv_int_to_words(n)
            };
            if let Some(fp) = c.get(2) {
                let ore: i128 = fp.as_str().parse().unwrap_or(0);
                if ore > 0 {
                    return format!("{nw} {u} och {} öre", sv_int_to_words(ore));
                }
            }
            format!("{nw} {u}")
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
            let u = match &c[1] {
                "€" => "euro",
                "$" => "dollar",
                _ => "pund",
            };
            format!("{} {u}", sv_decimal_to_words(&c[2]))
        },
    );

    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} procent", sv_decimal_to_words(&c[1]))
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
                "km/h" => "kilometer i timmen",
                "°C" | "℃" => "grader Celsius",
                "°F" => "grader Fahrenheit",
                "°" => "grader",
                "m²" => "kvadratmeter",
                "m³" => "kubikmeter",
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
            format!("{} {u}", sv_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| sv_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
