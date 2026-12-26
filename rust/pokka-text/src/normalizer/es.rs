//! Spanish (es) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_codes_and_phones,
    normalize_fractions_and_math, normalize_numeric_dates, normalize_numeric_ranges,
    normalize_short_model_codes, normalize_superscript_powers, normalize_unicode_minus,
    normalize_web_files_versions, normalize_zero_padded_hyphen_codes, prev_char, replace_bounded,
    HardTextLang, MathFracWords,
};
use regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::OnceLock;

const ES_ONES: &[&str] = &[
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
];
const ES_TENS: &[&str] = &[
    "",
    "diez",
    "veinte",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
];
const ES_HUNDREDS: &[&str] = &[
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
];
const ES_MONTHS: &[&str] = &[
    "",
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
];
const ES_LETTERS: [&str; 26] = [
    "a",
    "be",
    "ce",
    "de",
    "e",
    "efe",
    "ge",
    "hache",
    "i",
    "jota",
    "ka",
    "ele",
    "eme",
    "ene",
    "o",
    "pe",
    "cu",
    "erre",
    "ese",
    "te",
    "u",
    "uve",
    "doble uve",
    "equis",
    "i griega",
    "zeta",
];

fn es_apocopate(w: String) -> String {
    if let Some(stem) = w.strip_suffix("veintiuno") {
        format!("{stem}veintiún")
    } else if let Some(stem) = w.strip_suffix("uno") {
        format!("{stem}un")
    } else {
        w
    }
}

pub fn es_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("menos {}", es_int_to_words(-n));
    }
    if n < 30 {
        return ES_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        return if r == 0 {
            ES_TENS[q as usize].to_string()
        } else {
            format!("{} y {}", ES_TENS[q as usize], ES_ONES[r as usize])
        };
    }
    if n == 100 {
        return "cien".to_string();
    }
    if n < 1000 {
        let (q, r) = (n / 100, n % 100);
        return if r == 0 {
            ES_HUNDREDS[q as usize].to_string()
        } else {
            format!("{} {}", ES_HUNDREDS[q as usize], es_int_to_words(r))
        };
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "mil".to_string()
        } else {
            format!("{} mil", es_apocopate(es_int_to_words(q)))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", es_int_to_words(r))
        };
    }
    if n < 1_000_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = if q == 1 {
            "un millón".to_string()
        } else {
            format!("{} millones", es_apocopate(es_int_to_words(q)))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", es_int_to_words(r))
        };
    }
    es_digits_to_words(&n.to_string())
}

fn es_digits_to_words(s: &str) -> String {
    digits_to_words(s, ES_ONES, " ")
}

/// Split a Spanish-formatted number supporting both LatAm/US (`1,250.50`, `3.14`, `281,001`)
/// and European (`1.250,50`, `2,4`, `1.250.000`) separators.
/// Returns `(is_negative, clean_int_digits, Option<(frac_digits, is_dot_decimal)>)`.
fn split_es_num(raw: &str) -> (bool, String, Option<(String, bool)>) {
    let neg = raw.starts_with('-');
    let body: String = raw
        .trim_start_matches(['+', '-'])
        .chars()
        .filter(|&c| !matches!(c, ' ' | '\u{00A0}' | '\u{202F}'))
        .collect();
    let has_comma = body.contains(',');
    let has_dot = body.contains('.');
    if has_comma && has_dot {
        // Mixed separators: whichever appears last is unambiguously the decimal point.
        let last_comma = body.rfind(',').unwrap();
        let last_dot = body.rfind('.').unwrap();
        if last_dot > last_comma {
            let (ip, fp) = body.split_at(last_dot);
            return (
                neg,
                ip.replace([',', '.'], ""),
                Some((fp[1..].to_string(), true)),
            );
        }
        let (ip, fp) = body.split_at(last_comma);
        return (
            neg,
            ip.replace([',', '.'], ""),
            Some((fp[1..].to_string(), false)),
        );
    }
    if has_comma {
        let parts: Vec<&str> = body.split(',').collect();
        let is_thousands = if parts.len() >= 3 {
            !parts[0].is_empty()
                && parts[0].len() <= 3
                && parts[1..].iter().all(|g| g.len() == 3 && g.bytes().all(|b| b.is_ascii_digit()))
        } else {
            let (ip, fp) = (parts[0], parts[1]);
            fp.len() == 3
                && fp.bytes().all(|b| b.is_ascii_digit())
                && !ip.is_empty()
                && ip.len() <= 3
                && ip != "0"
        };
        if is_thousands {
            return (neg, body.replace(',', ""), None);
        }
        let (ip, fp) = body.split_once(',').unwrap();
        return (neg, ip.to_string(), Some((fp.to_string(), false)));
    }
    if has_dot {
        let parts: Vec<&str> = body.split('.').collect();
        let is_thousands = if parts.len() >= 3 {
            !parts[0].is_empty()
                && parts[0].len() <= 3
                && parts[1..].iter().all(|g| g.len() == 3 && g.bytes().all(|b| b.is_ascii_digit()))
        } else {
            let (ip, fp) = (parts[0], parts[1]);
            fp.len() == 3
                && fp.bytes().all(|b| b.is_ascii_digit())
                && !ip.is_empty()
                && ip.len() <= 3
                && ip != "0"
        };
        if is_thousands {
            return (neg, body.replace('.', ""), None);
        }
        let (ip, fp) = body.split_once('.').unwrap();
        return (neg, ip.to_string(), Some((fp.to_string(), true)));
    }
    (neg, body, None)
}

fn es_masculine_int_words(n: i128) -> String {
    es_apocopate(es_int_to_words(n))
}

fn es_feminine_int_words(n: i128) -> String {
    let w = es_int_to_words(n);
    if let Some(stem) = w.strip_suffix("uno") {
        format!("{stem}una")
    } else {
        w
    }
}

pub fn es_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_es_num(num_s);
    let head = if ip.is_empty() {
        "cero".to_string()
    } else {
        es_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some((fp, is_dot)) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            es_int_to_words(fp.parse().unwrap_or(0))
        } else {
            es_digits_to_words(&fp)
        };
        let sep = if is_dot { "punto" } else { "coma" };
        format!("{head} {sep} {tail}")
    } else {
        head
    };
    if neg {
        format!("menos {val}")
    } else {
        val
    }
}

fn es_currency_to_words(num_s: &str, sing: &str, plur: &str, sub_s: &str, sub_p: &str) -> String {
    let (neg, ip, fp_opt) = split_es_num(num_s);
    let pref = if neg { "menos " } else { "" };
    let n_int: i128 = ip.parse().unwrap_or(0);
    let is_fem = sing.ends_with('a');
    let fmt_int = |v: i128| {
        if is_fem {
            es_feminine_int_words(v)
        } else {
            es_masculine_int_words(v)
        }
    };
    if let Some((fp, _)) = fp_opt {
        if fp.len() == 2 {
            let cents: i128 = fp.parse().unwrap_or(0);
            let unit = if n_int == 1 { sing } else { plur };
            let int_w = fmt_int(n_int);
            if cents == 0 {
                return format!("{pref}{int_w} {unit}");
            }
            if n_int == 0 {
                let c_u = if cents == 1 { sub_s } else { sub_p };
                let c_w = es_masculine_int_words(cents);
                return format!("{pref}{c_w} {c_u}");
            }
            return format!("{pref}{int_w} {unit} con {}", es_int_to_words(cents));
        }
        return format!("{pref}{} {plur}", es_decimal_to_words(num_s));
    }
    let unit = if n_int == 1 { sing } else { plur };
    let int_w = fmt_int(n_int);
    format!("{pref}{int_w} {unit}")
}

fn preserves_sentence_period(after: &str) -> bool {
    let rest = after.trim_start();
    if rest.is_empty() {
        return true;
    }
    if let Some(first) = rest.chars().next() {
        first.is_uppercase() || matches!(first, '"' | '\'' | '”' | '’' | ')' | ']' | '»')
    } else {
        false
    }
}

fn should_apocopate_before(after: &str) -> bool {
    if !after.starts_with(char::is_whitespace) {
        return false;
    }
    let rest = after.trim_start();
    let word: String = rest
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect::<String>()
        .to_lowercase();
    if word.is_empty() {
        return false;
    }
    if matches!(
        word.as_str(),
        "año"
            | "años"
            | "día"
            | "días"
            | "dólar"
            | "dólares"
            | "euro"
            | "euros"
            | "peso"
            | "pesos"
            | "boliviano"
            | "bolivianos"
            | "sol"
            | "soles"
            | "centavo"
            | "centavos"
            | "céntimo"
            | "céntimos"
            | "mes"
            | "meses"
            | "minuto"
            | "minutos"
            | "segundo"
            | "segundos"
            | "metro"
            | "metros"
            | "kilómetro"
            | "kilómetros"
            | "gramo"
            | "gramos"
            | "kilo"
            | "kilos"
            | "litro"
            | "litros"
            | "grado"
            | "grados"
            | "punto"
            | "puntos"
            | "paso"
            | "pasos"
            | "lugar"
            | "lugares"
            | "boleto"
            | "boletos"
            | "billete"
            | "billetes"
            | "pasaje"
            | "pasajes"
            | "libro"
            | "libros"
            | "piso"
            | "pisos"
            | "cuarto"
            | "cuartos"
            | "país"
            | "países"
            | "estado"
            | "estados"
            | "hombre"
            | "hombres"
            | "niño"
            | "niños"
            | "hijo"
            | "hijos"
            | "amigo"
            | "amigos"
            | "cliente"
            | "clientes"
            | "paciente"
            | "pacientes"
            | "estudiante"
            | "estudiantes"
            | "viaje"
            | "viajes"
            | "coche"
            | "coches"
            | "tren"
            | "trenes"
            | "avión"
            | "aviones"
            | "vuelo"
            | "vuelos"
            | "problema"
            | "problemas"
            | "tema"
            | "temas"
            | "programa"
            | "programas"
            | "sistema"
            | "sistemas"
            | "idioma"
            | "idiomas"
            | "planeta"
            | "planetas"
            | "mapa"
            | "mapas"
            | "millón"
            | "millones"
            | "por"
    ) {
        return true;
    }
    if matches!(
        word.as_str(),
        "los"
            | "nos"
            | "unos"
            | "otros"
            | "todos"
            | "estos"
            | "esos"
            | "aquellos"
            | "ambos"
            | "menos"
            | "somos"
            | "vamos"
            | "estamos"
            | "tenemos"
            | "hemos"
            | "vimos"
            | "fuimos"
            | "dijimos"
            | "hicimos"
            | "pudimos"
            | "quisimos"
            | "sabemos"
            | "podemos"
            | "debemos"
            | "queremos"
    ) {
        return false;
    }
    word.ends_with("os") || word.ends_with("ores") || word.ends_with("ares")
}

fn es_ordinal_to_words(n: u32, fem: bool) -> Option<String> {
    let base = match n {
        1 => "primer",
        2 => "segund",
        3 => "tercer",
        4 => "cuart",
        5 => "quint",
        6 => "sext",
        7 => "séptim",
        8 => "octav",
        9 => "noven",
        10 => "décim",
        11 => "undécim",
        12 => "duodécim",
        20 => "vigésim",
        30 => "trigésim",
        50 => "quincuagésim",
        100 => "centésim",
        _ => return None,
    };
    Some(format!("{base}{}", if fem { "a" } else { "o" }))
}

fn es_format_date(day: u32, month: u32, year: Option<i128>, _prefix: &str) -> String {
    let d_w = es_int_to_words(day as i128);
    let m_w = ES_MONTHS.get(month as usize).copied().unwrap_or("");
    if let Some(y) = year {
        format!("{d_w} de {m_w} de {}", es_int_to_words(y))
    } else {
        format!("{d_w} de {m_w}")
    }
}

fn es_hard_cfg() -> &'static HardTextLang {
    static CFG: OnceLock<HardTextLang> = OnceLock::new();
    CFG.get_or_init(|| HardTextLang {
        dot: "punto",
        version_dot: "punto",
        slash: "barra",
        at: "arroba",
        dash: "guion",
        underscore: "guion bajo",
        colon: "dos puntos",
        plus: "más",
        number_word: "número",
        digits: [
            "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
        ],
        letters: Some(ES_LETTERS),
        date_preps: &[
            "el", "del", "al", "hasta", "desde", "antes", "después", "día",
        ],
        phone_preps: &[
            "llame",
            "llama",
            "llamar",
            "al",
            "teléfono",
            "tel",
            "número",
        ],
        int_to_words: es_int_to_words,
        format_date: es_format_date,
    })
}

struct EsTables {
    units_sp: HashMap<&'static str, (&'static str, &'static str)>,
    re_numero: Regex,
    re_h_range: Regex,
    re_dur_hm: Regex,
    re_h_standalone: Regex,
    re_colon_range: Regex,
    re_colon_time: Regex,
    re_ampm_hour: Regex,
    re_fstop: Regex,
    re_gen_frac: Regex,
    re_million_euro: Regex,
    re_euro: Regex,
    re_dollar: Regex,
    re_pound: Regex,
    re_bs_currency: Regex,
    re_sol_currency: Regex,
    re_iso_currency: Regex,
    re_percent: Regex,
    re_ordinal: Regex,
    re_ordinal_er: Regex,
    re_num_unit: Regex,
    re_unit_standalone: Regex,
    re_gate_code: Regex,
    re_24_7: Regex,
    re_amp: Regex,
    re_eeuu: Regex,
    re_abbrevs: Vec<(Regex, &'static str)>,
    re_num: Regex,
}

fn es_tables() -> &'static EsTables {
    static T: OnceLock<EsTables> = OnceLock::new();
    T.get_or_init(|| {
        let num = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?:[\s\u{00a0}]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)";
        let units_sp: HashMap<&'static str, (&'static str, &'static str)> = [
            ("°C", ("grado Celsius", "grados Celsius")),
            ("℃", ("grado Celsius", "grados Celsius")),
            ("°F", ("grado Fahrenheit", "grados Fahrenheit")),
            ("°", ("grado", "grados")),
            ("km/h", ("kilómetro por hora", "kilómetros por hora")),
            ("m/s²", ("metro por segundo al cuadrado", "metros por segundo al cuadrado")),
            ("m/s", ("metro por segundo", "metros por segundo")),
            ("m²", ("metro cuadrado", "metros cuadrados")),
            ("m³", ("metro cúbico", "metros cúbicos")),
            ("kWh", ("kilovatio hora", "kilovatios hora")),
            ("km", ("kilómetro", "kilómetros")),
            ("cm", ("centímetro", "centímetros")),
            ("mm", ("milímetro", "milímetros")),
            ("kg", ("kilogramo", "kilogramos")),
            ("mg", ("miligramo", "miligramos")),
            ("ml", ("mililitro", "mililitros")),
            ("ms", ("milisegundo", "milisegundos")),
            ("Hz", ("hercio", "hercios")),
            ("kHz", ("kilohercio", "kilohercios")),
            ("MHz", ("megahercio", "megahercios")),
            ("GHz", ("gigahercio", "gigahercios")),
            ("KB", ("kilobyte", "kilobytes")),
            ("MB", ("megabyte", "megabytes")),
            ("GB", ("gigabyte", "gigabytes")),
            ("TB", ("terabyte", "terabytes")),
            ("kW", ("kilovatio", "kilovatios")),
            ("MW", ("megavatio", "megavatios")),
            ("dB", ("decibelio", "decibelios")),
            ("m", ("metro", "metros")),
            ("s", ("segundo", "segundos")),
            ("g", ("gramo", "gramos")),
        ]
        .into_iter()
        .collect();

        EsTables {
            units_sp,
            re_numero: Regex::new(r"(?i)\bn\.?º\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)\b").unwrap(),
            re_h_range: Regex::new(r"(?i)\b([01]?\d|2[0-3])\s*[-–—]\s*([01]?\d|2[0-3])\s*h\.?\b")
                .unwrap(),
            re_dur_hm: Regex::new(r"(?i)\b(\d{1,2})\s*h\s*([0-5]\d)\b").unwrap(),
            re_h_standalone: Regex::new(&format!(r"(-?{num})\s*h(\.?)")).unwrap(),
            re_colon_range: Regex::new(
                r"\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)\b",
            )
            .unwrap(),
            re_colon_time: Regex::new(
                r"\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*(?i)(a\.?\s*m\.?|p\.?\s*m\.?))?",
            )
            .unwrap(),
            re_ampm_hour: Regex::new(r"\b([1-9]|1[0-2])\s*(?i)(a\.?\s*m\.?|p\.?\s*m\.?)").unwrap(),
            re_fstop: Regex::new(r"\b[fF]/(\d+(?:[.,]\d+)?)\b").unwrap(),
            re_gen_frac: Regex::new(r"\b(\d{1,4})/(\d{1,4})(?:\s+(s)\b)?").unwrap(),
            re_million_euro: Regex::new(&format!(r"(-?{num})\s*(M€|Md€|k€)")).unwrap(),
            re_euro: Regex::new(&format!(r"(-?{num})\s*€|(-?)€\s*({num})")).unwrap(),
            re_dollar: Regex::new(&format!(
                r"(-?)(?:US)?\$\s*({num})|(-?{num})\s*(?:US)?\$"
            ))
            .unwrap(),
            re_pound: Regex::new(&format!(r"(-?)£\s*({num})|(-?{num})\s*£")).unwrap(),
            re_bs_currency: Regex::new(&format!(r"\bBs\.?\s*(-?{num})")).unwrap(),
            re_sol_currency: Regex::new(&format!(r"\bS/\s*(-?{num})")).unwrap(),
            re_iso_currency: Regex::new(&format!(
                r"(-?{num})\s*(USD|EUR|GBP|MXN|COP|BOB|ARS|CLP|PEN|UYU|PYG|GTQ|CRC|DOP|BRL|JPY|CHF)\b|\b(USD|EUR|GBP|MXN|COP|BOB|ARS|CLP|PEN|UYU|PYG|GTQ|CRC|DOP|BRL|JPY|CHF)\s*(-?{num})"
            ))
            .unwrap(),
            re_percent: Regex::new(&format!(r"(-?{num})\s*%")).unwrap(),
            re_ordinal: Regex::new(r"\b(\d{1,3})\.?([ºª])").unwrap(),
            re_ordinal_er: Regex::new(r"(?i)\b(1|3)\.?er\b").unwrap(),
            re_num_unit: Regex::new(&format!(
                r"(-?{num})(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|dB|km|cm|mm|kg|mg|ml|ms)|\s+(m|s|g))"
            ))
            .unwrap(),
            re_unit_standalone: Regex::new(r"(?i)\b(km/h|m/s)\b").unwrap(),
            re_gate_code: Regex::new(
                r"\b((?i:puerta|andén|vía|sala|vuelo|terminal|piso|planta|mesa|habitación|bloque|asiento|apartamento))\s+(?:([A-Z])(\d{1,4})|(\d{1,4})([A-Z]))\b",
            )
            .unwrap(),
            re_24_7: Regex::new(r"\b24/7\b").unwrap(),
            re_amp: Regex::new(r"\s*&\s*").unwrap(),
            re_eeuu: Regex::new(r"\bEE\.\s*UU\.").unwrap(),
            re_abbrevs: vec![
                (Regex::new(r"\bUS\$").unwrap(), "dólares estadounidenses"),
                (Regex::new(r"(?i)\bc/\s+").unwrap(), "calle "),
                (Regex::new(r"\bSr\.").unwrap(), "Señor"),
                (Regex::new(r"\bSra\.").unwrap(), "Señora"),
                (Regex::new(r"\bSrta\.").unwrap(), "Señorita"),
                (Regex::new(r"\bDr\.").unwrap(), "Doctor"),
                (Regex::new(r"\bDra\.").unwrap(), "Doctora"),
                (Regex::new(r"\bLic\.").unwrap(), "Licenciado"),
                (Regex::new(r"\bIng\.").unwrap(), "Ingeniero"),
                (Regex::new(r"\bProf\.").unwrap(), "Profesor"),
                (Regex::new(r"\bProfa\.").unwrap(), "Profesora"),
                (Regex::new(r"\bArq\.").unwrap(), "Arquitecto"),
                (Regex::new(r"\bAv(?:da)?\.").unwrap(), "Avenida"),
                (Regex::new(r"\bUds\.|\bVds\.").unwrap(), "ustedes"),
                (Regex::new(r"\bUd\.|\bVd\.").unwrap(), "usted"),
                (Regex::new(r"(?i)\baprox\.").unwrap(), "aproximadamente"),
                (Regex::new(r"(?i)\bpágs\.").unwrap(), "páginas"),
                (Regex::new(r"(?i)\bpág\.").unwrap(), "página"),
                (Regex::new(r"(?i)\bnúm\.").unwrap(), "número"),
                (Regex::new(r"(?i)\btel\.").unwrap(), "teléfono"),
                (Regex::new(r"(?i)\bdpto\.|\bdepto\.").unwrap(), "departamento"),
                (Regex::new(r"(?i)\bp\.\s*ej\.").unwrap(), "por ejemplo"),
                (Regex::new(r"(?i)\betc\.").unwrap(), "etcétera"),
            ],
            re_num: Regex::new(&format!(r"(-?{num})")).unwrap(),
        }
    })
}

fn es_ampm_phrase(hh: i128, tag: &str) -> &'static str {
    if tag.to_ascii_lowercase().starts_with('a') {
        "de la mañana"
    } else if hh >= 8 && hh != 12 {
        "de la noche"
    } else {
        "de la tarde"
    }
}

fn es_followed_by_horas(after: &str) -> bool {
    let rest = after.trim_start();
    let word: String = rest
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect::<String>()
        .to_lowercase();
    matches!(word.as_str(), "hora" | "horas" | "hrs" | "hr")
}

fn es_iso_currency_names(code: &str) -> (&'static str, &'static str, &'static str, &'static str) {
    match code {
        "USD" => ("dólar", "dólares", "centavo", "centavos"),
        "EUR" => ("euro", "euros", "céntimo", "céntimos"),
        "GBP" => ("libra", "libras", "penique", "peniques"),
        "MXN" => ("peso mexicano", "pesos mexicanos", "centavo", "centavos"),
        "COP" => ("peso colombiano", "pesos colombianos", "centavo", "centavos"),
        "BOB" => ("boliviano", "bolivianos", "centavo", "centavos"),
        "ARS" => ("peso argentino", "pesos argentinos", "centavo", "centavos"),
        "CLP" => ("peso chileno", "pesos chilenos", "centavo", "centavos"),
        "PEN" => ("sol", "soles", "céntimo", "céntimos"),
        "UYU" => ("peso uruguayo", "pesos uruguayos", "centésimo", "centésimos"),
        "PYG" => ("guaraní", "guaraníes", "céntimo", "céntimos"),
        "GTQ" => ("quetzal", "quetzales", "centavo", "centavos"),
        "CRC" => ("colón", "colones", "céntimo", "céntimos"),
        "DOP" => ("peso dominicano", "pesos dominicanos", "centavo", "centavos"),
        "BRL" => ("real", "reales", "centavo", "centavos"),
        "JPY" => ("yen", "yenes", "sen", "sen"),
        "CHF" => ("franco suizo", "francos suizos", "céntimo", "céntimos"),
        _ => ("dólar", "dólares", "centavo", "centavos"),
    }
}

fn es_speak_time(hh: i128, mm: i128) -> String {
    let hw = if hh == 1 {
        "una".to_string()
    } else {
        es_int_to_words(hh)
    };
    if mm == 0 {
        if hh == 1 {
            "una en punto".to_string()
        } else {
            format!("{hw} horas")
        }
    } else if mm < 10 {
        format!("{hw} cero {}", ES_ONES[mm as usize])
    } else {
        format!("{hw} {}", es_int_to_words(mm))
    }
}

pub fn normalize_es(text: &str) -> String {
    let t = es_tables();
    let cfg = es_hard_cfg();

    let s = normalize_unicode_minus(text);
    let s = normalize_web_files_versions(&s, cfg);
    let s = normalize_numeric_dates(&s, cfg, false);

    // `n.º 7`, `n.º 773102`, `n.º 3B`, `n.º A12` before long-ID pass
    let s = cfg.replace_numbered_refs(&t.re_numero, &s);

    let s = normalize_codes_and_phones(&s, cfg);
    let s = normalize_zero_padded_hyphen_codes(&s, cfg);
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = es_decimal_to_words(base);
        if neg {
            format!("{b} a la menos {}", es_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} al cuadrado")
        } else if exp == 3 {
            format!("{b} al cubo")
        } else {
            format!("{b} a la {}", es_int_to_words(exp))
        }
    });

    // Time ranges, durations, colon times, a.m./p.m.
    let s = t
        .re_h_range
        .replace_all(&s, |c: &Captures| {
            format!(
                "{} a {} horas",
                es_int_to_words(c[1].parse().unwrap_or(0)),
                es_int_to_words(c[2].parse().unwrap_or(0))
            )
        })
        .into_owned();
    let s = t
        .re_dur_hm
        .replace_all(&s, |c: &Captures| {
            let h: i128 = c[1].parse().unwrap_or(0);
            let m: i128 = c[2].parse().unwrap_or(0);
            let h_unit = if h == 1 { "hora" } else { "horas" };
            let hw = if h == 1 {
                "una".to_string()
            } else {
                es_int_to_words(h)
            };
            if m == 0 {
                format!("{hw} {h_unit}")
            } else {
                format!("{hw} {h_unit} {}", es_int_to_words(m))
            }
        })
        .into_owned();
    let s = {
        let src = s;
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        for c in t.re_colon_range.captures_iter(&src) {
            let m = c.get(0).unwrap();
            out.push_str(&src[last..m.start()]);
            let h1: i128 = c[1].parse().unwrap_or(0);
            let m1: i128 = c[2].parse().unwrap_or(0);
            let h2: i128 = c[3].parse().unwrap_or(0);
            let m2: i128 = c[4].parse().unwrap_or(0);
            let p2 = if m2 == 0 && es_followed_by_horas(&src[m.end()..]) {
                if h2 == 1 {
                    "una".to_string()
                } else {
                    es_int_to_words(h2)
                }
            } else {
                es_speak_time(h2, m2)
            };
            out.push_str(&format!("{} a {p2}", es_speak_time(h1, m1)));
            last = m.end();
        }
        out.push_str(&src[last..]);
        out
    };
    let s = {
        let src = s;
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        let mut search_from = 0usize;
        while search_from <= src.len() {
            let Some(c) = t.re_colon_time.captures_at(&src, search_from) else {
                break;
            };
            let m = c.get(0).unwrap();
            let ok = !prev_char(&src, m.start()).is_some_and(|ch| ch.is_alphanumeric() || ch == ':')
                && !next_char(&src, m.end()).is_some_and(|ch| ch.is_alphanumeric() || ch == ':');
            if ok {
                out.push_str(&src[last..m.start()]);
                let hh: i128 = c[1].parse().unwrap_or(0);
                let mm: i128 = c[2].parse().unwrap_or(0);
                let after = &src[m.end()..];
                if let Some(ap) = c.get(3) {
                    let base = if mm == 0 {
                        if hh == 1 {
                            "una".to_string()
                        } else {
                            es_int_to_words(hh)
                        }
                    } else {
                        es_speak_time(hh, mm)
                    };
                    let dot = if ap.as_str().ends_with('.') && preserves_sentence_period(after) {
                        "."
                    } else {
                        ""
                    };
                    out.push_str(&format!("{base} {}{dot}", es_ampm_phrase(hh, ap.as_str())));
                } else if mm == 0 && es_followed_by_horas(after) {
                    if hh == 1 {
                        out.push_str("una");
                    } else {
                        out.push_str(&es_int_to_words(hh));
                    }
                } else {
                    out.push_str(&es_speak_time(hh, mm));
                }
                last = m.end();
                search_from = m.end();
            } else if m.start() < src.len() {
                search_from = m.start() + src[m.start()..].chars().next().unwrap().len_utf8();
            } else {
                break;
            }
        }
        out.push_str(&src[last..]);
        out
    };
    let s = {
        let src = s;
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        for c in t.re_ampm_hour.captures_iter(&src) {
            let m = c.get(0).unwrap();
            let ok = !prev_char(&src, m.start()).is_some_and(|ch| ch.is_alphanumeric() || ch == ':')
                && !next_char(&src, m.end()).is_some_and(|ch| ch.is_alphanumeric());
            if !ok {
                continue;
            }
            out.push_str(&src[last..m.start()]);
            let hh: i128 = c[1].parse().unwrap_or(0);
            let hw = if hh == 1 {
                "una".to_string()
            } else {
                es_int_to_words(hh)
            };
            let ap = &c[2];
            let dot = if ap.ends_with('.') && preserves_sentence_period(&src[m.end()..]) {
                "."
            } else {
                ""
            };
            out.push_str(&format!("{hw} {}{dot}", es_ampm_phrase(hh, ap)));
            last = m.end();
        }
        out.push_str(&src[last..]);
        out
    };
    let s = {
        let src = s;
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        for c in t.re_h_standalone.captures_iter(&src) {
            let m = c.get(0).unwrap();
            let ok = !prev_char(&src, m.start()).is_some_and(is_latin_alnum_or_slash)
                && !next_char(&src, m.end()).is_some_and(|ch| ch.is_alphanumeric());
            if !ok {
                continue;
            }
            out.push_str(&src[last..m.start()]);
            let num_s = &c[1];
            let (_, ip, fp) = split_es_num(num_s);
            let is_one = fp.is_none() && ip == "1";
            let num_w = if is_one {
                "una".to_string()
            } else if fp.is_none() {
                es_feminine_int_words(ip.parse().unwrap_or(0))
            } else {
                es_decimal_to_words(num_s)
            };
            let dot = if !c[2].is_empty() && preserves_sentence_period(&src[m.end()..]) {
                "."
            } else {
                ""
            };
            out.push_str(&format!(
                "{num_w} {}{dot}",
                if is_one { "hora" } else { "horas" }
            ));
            last = m.end();
        }
        out.push_str(&src[last..]);
        out
    };

    // Numeric ranges, photography f-stops, fractions & math
    let s = normalize_numeric_ranges(&s, "a", false, es_decimal_to_words);
    let s = t
        .re_fstop
        .replace_all(&s, |c: &Captures| format!("efe {}", es_decimal_to_words(&c[1])))
        .into_owned();
    let s = t.re_24_7.replace_all(&s, "veinticuatro siete").into_owned();
    const ES_MATH: MathFracWords = MathFracWords {
        and_half: "y medio",
        half: "medio",
        quarter: "un cuarto",
        three_quarters: "tres cuartos",
        third: "un tercio",
        two_thirds: "dos tercios",
        plus: "más",
        minus: "menos",
        times: "por",
        by: "por",
        equals: "es igual a",
        plus_minus: "más menos",
        gte: "mayor o igual a",
        lte: "menor o igual a",
    };
    let s = normalize_fractions_and_math(&s, &ES_MATH, true);
    let s = s.replace('≈', " aproximadamente ");
    let s = replace_bounded(
        &t.re_gen_frac,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == '/')
        },
        |c| {
            let num: i128 = c[1].parse().unwrap_or(0);
            let den: i128 = c[2].parse().unwrap_or(0);
            let base = format!("{} sobre {}", es_int_to_words(num), es_int_to_words(den));
            if c.get(3).is_some() {
                format!("{base} segundos")
            } else {
                base
            }
        },
    );

    // Currencies
    let s = replace_bounded(
        &t.re_million_euro,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let suf = match &c[2] {
                "M€" => "millones de euros",
                "Md€" => "mil millones de euros",
                _ => "mil euros",
            };
            format!("{} {suf}", es_decimal_to_words(&c[1]))
        },
    );
    let s = replace_bounded(
        &t.re_euro,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = if let Some(m1) = c.get(1) {
                m1.as_str().to_string()
            } else {
                format!("{}{}", &c[2], &c[3])
            };
            es_currency_to_words(&num, "euro", "euros", "céntimo", "céntimos")
        },
    );
    let s = replace_bounded(
        &t.re_dollar,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = if let Some(m2) = c.get(2) {
                format!("{}{}", &c[1], m2.as_str())
            } else {
                c[3].to_string()
            };
            es_currency_to_words(&num, "dólar", "dólares", "centavo", "centavos")
        },
    );
    let s = replace_bounded(
        &t.re_pound,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = if let Some(m2) = c.get(2) {
                format!("{}{}", &c[1], m2.as_str())
            } else {
                c[3].to_string()
            };
            es_currency_to_words(&num, "libra", "libras", "penique", "peniques")
        },
    );
    let s = replace_bounded(
        &t.re_bs_currency,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| es_currency_to_words(&c[1], "boliviano", "bolivianos", "centavo", "centavos"),
    );
    let s = replace_bounded(
        &t.re_sol_currency,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| es_currency_to_words(&c[1], "sol", "soles", "céntimo", "céntimos"),
    );
    let s = replace_bounded(
        &t.re_iso_currency,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| {
            let (num, code) = if let (Some(n), Some(co)) = (c.get(1), c.get(2)) {
                (n.as_str(), co.as_str())
            } else {
                (c.get(4).unwrap().as_str(), c.get(3).unwrap().as_str())
            };
            let (sing, plur, sub_s, sub_p) = es_iso_currency_names(code);
            es_currency_to_words(num, sing, plur, sub_s, sub_p)
        },
    );

    // Percentages & ordinals
    let s = replace_bounded(
        &t.re_percent,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| format!("{} por ciento", es_decimal_to_words(&c[1])),
    );
    let s = t
        .re_ordinal_er
        .replace_all(&s, |c: &Captures| {
            if &c[1] == "1" {
                "primer".to_string()
            } else {
                "tercer".to_string()
            }
        })
        .into_owned();
    let s = t
        .re_ordinal
        .replace_all(&s, |c: &Captures| {
            let n: u32 = c[1].parse().unwrap_or(0);
            let fem = &c[2] == "ª";
            es_ordinal_to_words(n, fem).unwrap_or_else(|| es_int_to_words(n as i128))
        })
        .into_owned();

    // Number + unit & standalone compound units
    let s = replace_bounded(
        &t.re_num_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let num_s = &c[1];
            let unit = c.get(2).or_else(|| c.get(3)).unwrap().as_str();
            let &(sing, plur) = t.units_sp.get(unit).unwrap();
            let (neg, ip, fp) = split_es_num(num_s);
            let is_one = !neg && fp.is_none() && ip == "1";
            let num_w = if fp.is_none() {
                let n: i128 = ip.parse().unwrap_or(0);
                let w = es_masculine_int_words(n);
                if neg {
                    format!("menos {w}")
                } else {
                    w
                }
            } else {
                es_decimal_to_words(num_s)
            };
            format!("{num_w} {}", if is_one { sing } else { plur })
        },
    );
    let s = t
        .re_unit_standalone
        .replace_all(&s, |c: &Captures| {
            if c[1].eq_ignore_ascii_case("km/h") {
                "kilómetros por hora".to_string()
            } else {
                "metros por segundo".to_string()
            }
        })
        .into_owned();

    // Gate/seat codes (`puerta B12`, `asiento 14C`), model codes, `&`, `EE. UU.` & abbreviations
    let s = cfg.replace_gate_codes(&t.re_gate_code, &s);
    let s = normalize_short_model_codes(&s, cfg);
    let s = replace_bounded(
        &t.re_amp,
        &s,
        |src, start, end| {
            prev_char(src, start).is_some_and(|c| c.is_alphanumeric())
                && next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |_| " y ".to_string(),
    );
    let s = {
        let src = s;
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        for m in t.re_eeuu.find_iter(&src) {
            out.push_str(&src[last..m.start()]);
            let dot = if preserves_sentence_period(&src[m.end()..]) {
                "."
            } else {
                ""
            };
            out.push_str(&format!("Estados Unidos{dot}"));
            last = m.end();
        }
        out.push_str(&src[last..]);
        out
    };
    let mut s = s;
    for (re, repl) in &t.re_abbrevs {
        s = re.replace_all(&s, *repl).into_owned();
    }

    // Remaining numbers & decimals (with masculine apocopation before nouns)
    let s = {
        let src = s;
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        let mut search_from = 0usize;
        while search_from <= src.len() {
            let Some(c) = t.re_num.captures_at(&src, search_from) else {
                break;
            };
            let m = c.get(0).unwrap();
            let ok = !prev_char(&src, m.start()).is_some_and(is_latin_alnum_or_slash)
                && !next_char(&src, m.end()).is_some_and(is_latin_alnum_or_slash);
            if ok {
                out.push_str(&src[last..m.start()]);
                let (neg, ip, fp) = split_es_num(&c[1]);
                if fp.is_none() && should_apocopate_before(&src[m.end()..]) {
                    let n: i128 = ip.parse().unwrap_or(0);
                    let w = es_masculine_int_words(n);
                    if neg {
                        out.push_str(&format!("menos {w}"));
                    } else {
                        out.push_str(&w);
                    }
                } else {
                    out.push_str(&es_decimal_to_words(&c[1]));
                }
                last = m.end();
                search_from = m.end();
            } else if m.start() < src.len() {
                search_from = m.start() + src[m.start()..].chars().next().unwrap().len_utf8();
            } else {
                break;
            }
        }
        out.push_str(&src[last..]);
        out
    };

    collapse_ws(&s)
}
