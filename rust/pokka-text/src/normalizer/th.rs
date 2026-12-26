//! Thai (th) text normalizer.
//! Expects Thai digits (`๐-๙`) to have been mapped to ASCII by `mod.rs`.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const TH_DIGITS: [&str; 10] = [
    "ศูนย์",
    "หนึ่ง",
    "สอง",
    "สาม",
    "สี่",
    "ห้า",
    "หก",
    "เจ็ด",
    "แปด",
    "เก้า",
];

fn th_under_million(n: i128, has_higher: bool) -> String {
    if n == 0 {
        return String::new();
    }
    let places: &[(i128, &str)] = &[
        (100_000, "แสน"),
        (10_000, "หมื่น"),
        (1_000, "พัน"),
        (100, "ร้อย"),
        (10, "สิบ"),
        (1, ""),
    ];
    let mut out = String::new();
    let mut rem = n;
    let mut emitted_higher = has_higher;
    for &(div, place) in places {
        let d = (rem / div) as usize;
        rem %= div;
        if d == 0 {
            continue;
        }
        if div == 10 {
            match d {
                1 => out.push_str("สิบ"),
                2 => out.push_str("ยี่สิบ"),
                _ => {
                    out.push_str(TH_DIGITS[d]);
                    out.push_str("สิบ");
                }
            }
        } else if div == 1 {
            if d == 1 && emitted_higher {
                out.push_str("เอ็ด");
            } else {
                out.push_str(TH_DIGITS[d]);
            }
        } else {
            out.push_str(TH_DIGITS[d]);
            out.push_str(place);
        }
        emitted_higher = true;
    }
    out
}

pub fn th_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("ลบ{}", th_int_to_words(-n));
    }
    if n == 0 {
        return "ศูนย์".to_string();
    }
    if n < 1_000_000 {
        return th_under_million(n, false);
    }
    let (q, r) = (n / 1_000_000, n % 1_000_000);
    let head = format!("{}ล้าน", th_int_to_words(q));
    if r == 0 {
        head
    } else {
        format!("{head}{}", th_under_million(r, true))
    }
}

fn th_digits_to_words(s: &str) -> String {
    digits_to_words(s, &TH_DIGITS, "")
}

pub fn th_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        format!(
            "{}จุด{}",
            th_int_to_words(ip.parse().unwrap_or(0)),
            th_digits_to_words(fp)
        )
    } else {
        th_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("ลบ{out}")
    } else {
        out
    }
}

fn th_num_boundary_ok(src: &str, start: usize, end: usize) -> bool {
    let bad_prev = prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/');
    let bad_next = next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/');
    !bad_prev && !bad_next
}

struct ThRes {
    re_time: Regex,
    re_temp: Regex,
    re_baht_pre: Regex,
    re_baht_post: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_range: Regex,
    re_num: Regex,
}

fn th_res() -> &'static ThRes {
    static R: OnceLock<ThRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:,\d{3})+|\d+)";
        let num = format!(r"-?{ip}(?:\.\d+)?");
        ThRes {
            re_time: Regex::new(r"(\d{1,2}):(\d{2})(?:\s*น\.)?").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_baht_pre: Regex::new(&format!(r"฿\s*({ip})(?:\.(\d{{2}}))?")).unwrap(),
            re_baht_post: Regex::new(&format!(r"({ip})(?:\.(\d{{2}}))?\s*บาท")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(\$|€|£|¥)\s*({num})")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(r"({num})\s*(km/h|m²|m³|km|kg|mg|ml|cm|mm)")).unwrap(),
            re_range: Regex::new(&format!(r"({ip}(?:\.\d+)?)\s*[-–—~]\s*({ip}(?:\.\d+)?)"))
                .unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

fn th_baht(int_raw: &str, satang_opt: Option<&str>) -> String {
    let n: i128 = int_raw.replace(',', "").parse().unwrap_or(0);
    if let Some(st_s) = satang_opt {
        let st: i128 = st_s.parse().unwrap_or(0);
        if st > 0 {
            if n == 0 {
                return format!("{}สตางค์", th_int_to_words(st));
            }
            return format!("{}บาท{}สตางค์", th_int_to_words(n), th_int_to_words(st));
        }
    }
    format!("{}บาท", th_int_to_words(n))
}

pub fn normalize_th(text: &str) -> String {
    let r = th_res();
    let s = normalize_unicode_minus(text);

    // Superscript powers (10⁻¹², 10⁶, 2², 2³)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = th_decimal_to_words(base);
        if neg {
            format!("{b}ยกกำลังลบ{}", th_int_to_words(exp))
        } else {
            format!("{b}ยกกำลัง{}", th_int_to_words(exp))
        }
    });

    // Times (14:30 น. / 14:30)
    let s = replace_bounded(
        &r.re_time,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == ':')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == ':')
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(99);
            let mm: i128 = c[2].parse().unwrap_or(99);
            if (0..=23).contains(&hh) && (0..=59).contains(&mm) {
                if mm == 0 {
                    format!("{}นาฬิกา", th_int_to_words(hh))
                } else {
                    format!("{}นาฬิกา{}นาที", th_int_to_words(hh), th_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    // Temperatures
    let s = r
        .re_temp
        .replace_all(&s, |c: &Captures| {
            let unit = match &c[2] {
                "°C" | "℃" => "องศาเซลเซียส",
                _ => "องศาฟาเรนไฮต์",
            };
            format!("{}{unit}", th_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Baht & foreign currencies
    let s = replace_bounded(&r.re_baht_pre, &s, th_num_boundary_ok, |c| {
        th_baht(&c[1], c.get(2).map(|m| m.as_str()))
    });
    let s = replace_bounded(
        &r.re_baht_post,
        &s,
        |src, start, _end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.')
        },
        |c| th_baht(&c[1], c.get(2).map(|m| m.as_str())),
    );
    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric())
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let unit = match &c[1] {
                "$" => "ดอลลาร์",
                "€" => "ยูโร",
                "£" => "ปอนด์",
                _ => "เยน",
            };
            format!("{}{unit}", th_decimal_to_words(&c[2]))
        },
    );

    // Percentages
    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{}เปอร์เซ็นต์", th_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Units
    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => "กิโลเมตรต่อชั่วโมง",
                "m²" => "ตารางเมตร",
                "m³" => "ลูกบาศก์เมตร",
                "km" => "กิโลเมตร",
                "kg" => "กิโลกรัม",
                "mg" => "มิลลิกรัม",
                "ml" => "มิลลิลิตร",
                "cm" => "เซนติเมตร",
                "mm" => "มิลลิเมตร",
                other => other,
            };
            format!("{}{u}", th_decimal_to_words(&c[1]))
        },
    );

    // Numeric ranges (10-20 -> สิบถึงยี่สิบ)
    let s = replace_bounded(
        &r.re_range,
        &s,
        |src, start, end| {
            th_num_boundary_ok(src, start, end)
                && !prev_char(src, start).is_some_and(|c| c == '-' || c == '/')
                && !next_char(src, end).is_some_and(|c| c == '-' || c == '/')
        },
        |c| {
            format!(
                "{}ถึง{}",
                th_decimal_to_words(&c[1]),
                th_decimal_to_words(&c[2])
            )
        },
    );

    // Remaining standalone numbers
    let s = replace_bounded(&r.re_num, &s, th_num_boundary_ok, |c| {
        th_decimal_to_words(&c[1])
    });

    collapse_ws(&s)
}
