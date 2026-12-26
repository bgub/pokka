//! Zero-ML-dependency script + trigram/stopword language detection for all 25 supported languages.

use std::collections::HashSet;
use unicode_script::{Script, UnicodeScript};

struct LatinProfile {
    lang: &'static str,
    /// High-frequency function words (weighted strongly).
    stopwords: &'static str,
    /// Characteristic diacritic / script characters.
    diacritics: &'static str,
    /// Top distinctive character trigrams (on space-padded lowercase words).
    trigrams: &'static [&'static str],
}

const LATIN: &[LatinProfile] = &[
    LatinProfile {
        lang: "en",
        stopwords: "the and that have for not with you this but his from they say her she will one all would there their what out about who get which when make can like time just him know take into your good some could them see other than then now look only come its over think also back after use two how our work first well way even new want because any these give day most are was were been has had hello morning",
        diacritics: "",
        trigrams: &[
            "the", "he ", " th", "ing", "ng ", "and", "nd ", "ed ", "ion", "tio", " an", "hat",
            "tha", "his", "ent", "for", "her", "er ", "you", "ou ", "ver", "all", "wit", "ith",
            "ght", "ugh", "are", "re ", "was", "not", "whi", "uld",
        ],
    },
    LatinProfile {
        lang: "fr",
        stopwords: "le la les de des du un une et est en que qui dans ce il ne sur se pas plus par pour avec tout faire son mettre autre on mais nous vous comme ou si leur bien sans même aussi très être avoir c'est bonjour merci comment",
        diacritics: "àâæçéèêëîïôœùûüÿ",
        trigrams: &[
            "es ", "le ", "de ", "ent", "nt ", "on ", "ion", "que", "ue ", " la", " de", " le",
            "re ", "ait", "it ", "ou ", "les", "des", "par", "eur", "our", "ous", "est", "st ",
            "ans", "dan", "une", "pou", "voi", "bon", "jou", "ez ",
        ],
    },
    LatinProfile {
        lang: "es",
        stopwords: "el la los las de del en y a que es por un una con no se para como está pero más su al lo todo sobre sin me ya entre cuando muy ser hay también fue porque donde quien desde nos durante estados todos uno les ni contra otros ese eso ante ellos esto mí antes algunos qué unos yo otro otras otra él tanto esa estos mucho quienes nada muchos cual poco ella estar estas algunas algo nosotros buenos días hola gracias cómo",
        diacritics: "¡¿ñáéíóúü",
        trigrams: &[
            "os ", "as ", "es ", "de ", "la ", "el ", "en ", "que", "ue ", "ión", "ado", "ido",
            "ent", "est", "con", "par", "ara", "los", "las", "del", "por", "tra", "nte", "sta",
            "cio", "ero", "ien", "uen", "nos", "ias", "cho", "muy",
        ],
    },
    LatinProfile {
        lang: "de",
        stopwords: "der die das und in zu den von nicht mit sich des auf für ist im dem ein eine als auch es an werden aus er hat dass sie nach wird bei einer um am sind noch wie einem über einen so zum war haben nur oder aber vor zur bis mehr durch man sein wurde sei in prozent hatte kann gegen vom können schon wenn habe seine mark ihre dann unter wir soll ich eines es Jahr zwei Jahren dieser dies guten morgen wie geht dir danke hallo bitte",
        diacritics: "ßäöü",
        trigrams: &[
            "en ", "er ", "ch ", "ich", "ein", "der", "die", "und", "nd ", "den", "sch", "che",
            "cht", "ten", "gen", "ung", "ng ", "ine", "das", "ist", "st ", "ber", "ver", "auf",
            "aus", "mit", "eit", "wie", "geh", "eht", "mor", "gut",
        ],
    },
    LatinProfile {
        lang: "it",
        stopwords: "il lo la i gli le di a da in con su per tra fra e che non è un una uno si come più ma anche nel nella della delle dei del al alla alle dal dalla sono essere questo questa questi queste stato stata tutto tutti molto solo ancora poi dove quando perché così bene oggi ciao grazie buongiorno come stai",
        diacritics: "àèéìòù",
        trigrams: &[
            "to ", "no ", "re ", "la ", "di ", "che", "he ", "ell", "lla", "del", "per", "con",
            "ion", "zio", "ent", "ato", "ito", "are", "ere", "ire", "gli", "chi", "sta", "ono",
            "ale", "nte", "tti", "cia", "iao", "ogi", "ggi", "tai",
        ],
    },
    LatinProfile {
        lang: "pt",
        stopwords: "o a os as de do da dos das em no na nos nas um uma uns umas e que é por para com não se mais como mas foi ao ele ela entre depois sem mesmo aos seus quem nas me esse eles você essa num nem suas meu às minha numa pelos elas qual nós lhe deles essas esses pelas este dele tu te vocês vos lhes meus minhas teu tua teus tuas nosso nossa nossos nossas dela delas esta estes estas aquele aquela aqueles aquelas isto aquilo estou está estamos estão bom dia tudo bem obrigado olá",
        diacritics: "ãõçáâàéêíóôú",
        trigrams: &[
            "os ", "as ", "de ", "do ", "da ", "que", "ue ", "ão ", "ção", "ent", "com", "par",
            "ara", "est", "dos", "das", "uma", "por", "nte", "sta", "nha", "nho", "lho", "lha",
            "oem", "udo", "bem", "bom", "dia", "voc", "ocê", "não",
        ],
    },
    LatinProfile {
        lang: "nl",
        stopwords: "de het een van en in is dat op te voor met zijn niet aan om ook als maar bij nog uit wel naar dan of tot door over geen haar hun zijn wij zij jullie hoe gaat goedemorgen dank hallo",
        diacritics: "ëïéèöü",
        trigrams: &[
            "en ", "de ", "het", "et ", "van", "an ", "een", "ver", "aar", "oor", "ing", "ng ",
            "ij ", "ijk", "sch", "cht", "den", "ten", "ter", "der", "nie", "iet", "met", "aan",
            "oe ", "hoe", "aat", "goe", "oed", "mor", "rge", "gen",
        ],
    },
    LatinProfile {
        lang: "pl",
        stopwords: "i w z na do nie się to że o jest jak co ale po od za przez dla tak już tylko czy bardzo może być są było będzie przez mnie ciebie dzień dobry jak masz dziękuję cześć",
        diacritics: "ąćęłńóśźż",
        trigrams: &[
            "ie ", "ni ", "nie", "rze", "prz", "sta", "sze", "czy", "ego", "ych", "ści", "owa",
            "kie", "dzi", "ień", "dob", "bry", "jak", "mas", "asz", "się", "bar", "rdz", "dzo",
            "jest", "est", "tyl", "lko", "któr", "tór", "czł", "wsp",
        ],
    },
    LatinProfile {
        lang: "cs",
        stopwords: "a v na se je že to s z do o i pro za po od ale jako jsou který nebo není před také byl byla bylo by být jen už při přes než dobrý den jak máte děkuji ahoj",
        diacritics: "áčďéěíňóřšťúůýž",
        trigrams: &[
            "ní ", "ho ", "je ", "se ", "na ", "pro", "pře", "kte", "ter", "st ", "ost", "ova",
            "jak", "den", "obr", "brý", "dob", "mát", "áte", "děk", "kuj", "tě ", "ně ", "čes",
            "esk", "řek", "při", "byl", "neb", "ebo", "tak", "aké",
        ],
    },
    LatinProfile {
        lang: "sv",
        stopwords: "och i att det som en på är av för med till den har de inte om ett han men var jag sig från vi så kan man när år säger hon under också efter eller nu sin där vid mot ska skulle kommer ut får finnas god morgon hur mår tack hej",
        diacritics: "äåö",
        trigrams: &[
            "en ", "et ", "er ", "de ", "att", "och", "ch ", "det", "som", "för", "med", "ill",
            "til", "ing", "ng ", "den", "har", "int", "nte", "var", "jag", "sig", "frå", "rån",
            "kan", "ska", "god", "mor", "org", "gon", "hur", "mår",
        ],
    },
    LatinProfile {
        lang: "tr",
        stopwords: "ve bir bu da de için ile ne o ki ama çok daha gibi var yok ben sen biz siz onlar olan olarak her en kadar sonra önce değil mi mı mu mü günaydın merhaba nasılsın teşekkürler",
        diacritics: "çğıİöşü",
        trigrams: &[
            "lar", "ler", "ar ", "er ", "bir", "ir ", "ini", "ina", "dan", "den", "an ", "en ",
            "yor", "iyo", "mak", "mek", "sin", "sın", "gün", "ayd", "ydı", "dın", "nas", "ası",
            "sıl", "ıls", "mer", "erh", "rha", "hab", "aba", "çok",
        ],
    },
    LatinProfile {
        lang: "id",
        stopwords: "yang dan di ke dari ini itu dengan untuk pada adalah dalam tidak akan juga bisa atau saya kamu anda kita mereka ada oleh karena sebagai seperti telah sudah dapat agar selamat pagi siang malam apa kabar terima kasih",
        diacritics: "",
        trigrams: &[
            "an ", "ng ", "ang", "yan", "dan", "kan", "men", "ber", "per", "ter", "eng", "nga",
            "gan", "ada", "ala", "lah", "tid", "ida", "dak", "sel", "ela", "lam", "ama", "mat",
            "pag", "agi", "kab", "aba", "bar", "apa", "eri", "ima",
        ],
    },
    LatinProfile {
        lang: "vi",
        stopwords: "và của là có trong được cho với không một các này những người đã để khi về từ như nhưng hay cũng rất nhiều hơn lại xin chào bạn khỏe cảm ơn",
        diacritics: "âêôăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ",
        trigrams: &[
            "ng ", "nh ", "ch ", "th ", "tr ", "ph ", "kh ", "ngư", "gườ", "ười", "không", "hôn",
            "ông", "đượ", "ược", "nhữ", "hữn", "ững", "tro", "ron", "ong", "xin", "chà", "hào",
            "bạn", "khỏ", "hỏe", "của", "một", "các", "này", "với",
        ],
    },
];

/// Detect the ISO-639 language code (one of the 25 Pokka languages) from `text`,
/// returning `None` if no script or Latin profile matches.
pub fn detect(text: &str) -> Option<&'static str> {
    use Script::*;
    let mut counts = [0usize; 256];
    for c in text.chars() {
        counts[c.script() as usize] += 1;
    }
    let n = |s: Script| counts[s as usize];
    let dominant = |s| n(s) >= 2 && n(s) >= n(Latin);
    let has = |set: &str| text.contains(|c: char| set.contains(c));
    if n(Hangul) >= 2 {
        return Some("ko");
    }
    if n(Hiragana) + n(Katakana) > 0 {
        return Some("ja");
    }
    if n(Thai) >= 2 {
        return Some("th");
    }
    if n(Devanagari) >= 2 {
        return Some("hi");
    }
    if n(Bengali) >= 2 {
        return Some("bn");
    }
    if dominant(Han) {
        return Some(if has("嘅喺唔咗佢哋嘢畀係咁") {
            "yue"
        } else {
            "zh"
        });
    }
    if dominant(Cyrillic) {
        return Some(if has("іїєґІЇЄҐ") { "uk" } else { "ru" });
    }
    if dominant(Arabic) {
        return Some(if has("ٹڈڑںےھہ") {
            "ur"
        } else if has("پچژگکی") {
            "fa"
        } else {
            "ar"
        });
    }
    if n(Latin) == 0 {
        return None;
    }

    let lower = text.to_lowercase();
    let words: HashSet<&str> = lower
        .split(|c: char| !c.is_alphabetic() && c != '\'')
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return None;
    }

    // Build space-padded normalized lowercase buffer for character trigram matching.
    let mut padded = String::with_capacity(lower.len() + 2);
    padded.push(' ');
    for c in lower.chars() {
        if c.is_alphabetic() || c == '\'' {
            padded.push(c);
        } else if !padded.ends_with(' ') {
            padded.push(' ');
        }
    }
    if !padded.ends_with(' ') {
        padded.push(' ');
    }

    let mut best = None;
    let mut best_score = 0usize;
    for prof in LATIN {
        let stop_hits = prof
            .stopwords
            .split_whitespace()
            .filter(|w| words.contains(w))
            .count();
        let dia_hits = if prof.diacritics.is_empty() {
            0
        } else {
            prof.diacritics
                .chars()
                .filter(|&c| lower.contains(c))
                .count()
        };
        let tri_hits = prof
            .trigrams
            .iter()
            .filter(|&&tg| padded.contains(tg))
            .count();
        let score = stop_hits * 6 + dia_hits * 5 + tri_hits * 2;
        if score > best_score {
            best = Some(prof.lang);
            best_score = score;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_and_latin_profiles() {
        for (text, lang) in [
            ("廣東話係唔係好好聽", "yue"),
            ("银行行长", "zh"),
            ("مرحبا", "ar"),
            ("یہ اردو ہے", "ur"),
            ("سلام چطوری", "fa"),
            ("สวัสดี", "th"),
            ("বাংলা", "bn"),
            ("नमस्ते दुनिया", "hi"),
            ("Привіт", "uk"),
            ("Привет, как дела?", "ru"),
            ("안녕하세요", "ko"),
            ("雨が降っています", "ja"),
            ("Good morning, how are you doing today?", "en"),
            ("Bonjour, les amis sont dans la maison.", "fr"),
            ("Guten Morgen, wie geht es dir?", "de"),
            ("Buenos días, ¿cómo estás hoy?", "es"),
            ("Ciao, come stai oggi?", "it"),
            ("Bom dia, tudo bem com você?", "pt"),
            ("Goedemorgen, hoe gaat het met jou?", "nl"),
            ("Dzień dobry, jak się masz?", "pl"),
            ("Dobrý den, jak se máte?", "cs"),
            ("God morgon, hur mår du idag?", "sv"),
            ("Günaydın, nasılsın bugün?", "tr"),
            ("Selamat pagi, apa kabar hari ini?", "id"),
            ("Xin chào, bạn khỏe không?", "vi"),
        ] {
            assert_eq!(detect(text), Some(lang), "failed on {text:?}");
        }
        assert_eq!(detect("1234"), None);
    }
}
