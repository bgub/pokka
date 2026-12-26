use pokka_text::{is_supported_language, normalize, normalize_with, NormalizeOptions};
use regex::Regex;

fn norm_en(s: &str) -> String {
    normalize_with(
        s,
        "en",
        &NormalizeOptions {
            variety: Some("en-US"),
            ..Default::default()
        },
    )
}

#[test]
fn unit_code_normalization_and_preservations() {
    assert_eq!(
        norm_en("Dr. Chen scheduled the follow-up at 3:45 PM on Oct. 14, 2026 in Suite 402B."),
        "Doctor Chen scheduled the follow-up at three forty-five P M on October fourteenth, twenty twenty-six in Suite four oh two B."
    );

    assert_eq!(norm_en("Apt 12A"), "Apt twelve A");
    assert_eq!(norm_en("Apt. 4B"), "Apt. four B");
    assert_eq!(norm_en("Apartment 3C"), "Apartment three C");
    assert_eq!(norm_en("Room 101A"), "Room one oh one A");
    assert_eq!(norm_en("Room 400B"), "Room four hundred B");
    assert_eq!(norm_en("Room 412B"), "Room four twelve B");
    assert_eq!(norm_en("Room 05A"), "Room oh five A");
    assert_eq!(norm_en("Unit 7B"), "Unit seven B");
    assert_eq!(norm_en("Gate 14B"), "Gate fourteen B");
    assert_eq!(norm_en("Gate B14"), "Gate B fourteen");
    assert_eq!(norm_en("Building 4A"), "Building four A");
    assert_eq!(norm_en("Bldg. 2C"), "Bldg. two C");
    assert_eq!(norm_en("Floor 5B"), "Floor five B");
    assert_eq!(norm_en("Terminal 2E"), "Terminal two E");
    assert_eq!(norm_en("Section 108C"), "Section one oh eight C");
    assert_eq!(norm_en("Lot 42A"), "Lot forty-two A");
    assert_eq!(norm_en("Box 19B"), "Box nineteen B");
    assert_eq!(norm_en("No. 402B"), "Number four oh two B");
    assert_eq!(norm_en("Flight 1204B"), "Flight twelve oh four B");
    assert_eq!(norm_en("Flight 1200A"), "Flight twelve hundred A");
    assert_eq!(norm_en("Flight 2000A"), "Flight two thousand A");
    assert_eq!(norm_en("Suite 32B"), "Suite thirty-two B");

    assert_eq!(
        norm_en("3D 4K 8K 5G 4G MP3"),
        "three D four K eight K five G four G M P three"
    );
    assert_eq!(norm_en("1080p 720p H264"), "1080p 720p H264");
    assert_eq!(
        norm_en("1st 2nd 3rd 4th 21st"),
        "first second third fourth twenty-first"
    );
    assert_eq!(
        norm_en("100ms 24kHz 3.5kg 50mg 10km 2GB 16MB 48GB"),
        "one hundred milliseconds twenty-four kilohertz three point five kilograms fifty milligrams ten kilometers two gigabytes sixteen megabytes forty-eight gigabytes"
    );
    assert_eq!(norm_en("a 32B parameter model"), "a 32B parameter model");
    assert_eq!(norm_en("32B"), "32B");
    assert_eq!(
        norm_en("10am and 3pm in the 2020s"),
        "ten A M and three P M in the twenty twenties"
    );
    assert_eq!(
        norm_en("Q3 revenue was $1,482.50, up 37.5%."),
        "Q three revenue was one thousand four hundred eighty-two dollars and fifty cents, up thirty-seven point five percent."
    );
    assert_eq!(norm_en("Suite 402BC"), "Suite 402BC");
}

#[test]
fn calendar_abbreviation_and_date_normalization() {
    assert_eq!(
        norm_en("Meeting on Mon, Oct. 15, 2026 at 3:30 PM."),
        "Meeting on Monday, October fifteenth, twenty twenty-six at three thirty P M"
    );
    assert_eq!(
        norm_en("Meeting on Mon Oct 15 at 3pm."),
        "Meeting on Monday October fifteenth at three P M"
    );
    assert_eq!(
        norm_en("Born Jan 3rd, 1998 and graduated Dec 2026."),
        "Born January third, nineteen ninety-eight and graduated December twenty twenty-six."
    );
    assert_eq!(
        norm_en("Submitted on 15 Oct 2026 and 3rd Jan."),
        "Submitted on fifteen October twenty twenty-six and third January."
    );
    assert_eq!(
        norm_en("See you in Oct. We will review in Jan."),
        "See you in October. We will review in January."
    );
    assert_eq!(
        norm_en("Q4 runs Oct–Dec; Q1 runs Jan-Mar."),
        "Q four runs October through December; Q one runs January through March."
    );
    assert_eq!(
        norm_en("Open Mon-Fri, 9am to 5pm; closed Sat–Sun."),
        "Open Monday through Friday, nine A M to five P M; closed Saturday through Sunday."
    );
    assert_eq!(
        norm_en("Due by Fri at 5pm; let's meet on Wed or next Sun."),
        "Due by Friday at five P M; let's meet on Wednesday or next Sunday."
    );
    assert_eq!(
        norm_en("Tues. at noon works, or Thurs. morning."),
        "Tuesday at noon works, or Thursday morning."
    );
    assert_eq!(
        norm_en("October 1, 2026 and May 2026."),
        "October first, twenty twenty-six and May twenty twenty-six."
    );
    assert_eq!(
        norm_en("The Sun rose while Jan Smith and Jun Takahashi sat quietly."),
        "The Sun rose while Jan Smith and Jun Takahashi sat quietly."
    );
    assert_eq!(
        norm_en("Rate is 5.9% APR and do not mar the finish."),
        "Rate is five point nine percent APR and do not mar the finish."
    );
    assert_eq!(
        norm_en("He met Jan. They will wed in the sun."),
        "He met Jan. They will wed in the sun."
    );
}

#[test]
fn hard_text_en_fr_es_pt_de() {
    assert_eq!(
        norm_en("Order 48213907 ships on 14/03 and arrives in 3-5 days."),
        "Order four eight two one three nine zero seven ships on March fourteenth and arrives in three to five days."
    );
    assert_eq!(
        norm_en("Call 020 7946 0018 between 9-5 to confirm booking AB-4471-Z."),
        "Call zero two zero, seven nine four six, zero zero one eight between nine to five to confirm booking A B, four four seven one, Z."
    );
    assert_eq!(
        norm_en("Refund of €42 for order #773102 was issued on 09/10."),
        "Refund of forty-two euros for order number seven seven three one zero two was issued on October ninth."
    );
    assert_eq!(
        norm_en("Your flight BA-2490 departs at 07:05 from gate B12."),
        "Your flight B A, two four nine zero departs at seven oh five from gate B twelve."
    );
    assert_eq!(
        norm_en("Version 2.4.1 adds 3 fixes and 12 new icons."),
        "Version two point four point one adds three fixes and twelve new icons."
    );
    assert_eq!(
        norm_en("The speed limit is 80-100 km/h on that road."),
        "The speed limit is eighty to one hundred kilometers per hour on that road."
    );
    assert_eq!(
        norm_en("The sum 12 + 8 = 20 is correct."),
        "The sum twelve plus eight equals twenty is correct."
    );
    assert_eq!(
        norm_en("The train leaves at 14:30 from platform 3 and takes 2h 15."),
        "The train leaves at fourteen thirty from platform three and takes two hours fifteen."
    );
    assert_eq!(
        norm_en("Check report_final_v3.pdf at status.example.com."),
        "Check report underscore final underscore V three dot P D F at status dot example dot com."
    );
    assert_eq!(
        norm_en("Add 3/4 cup and 1/2 teaspoon."),
        "Add three quarters cup and one half teaspoon."
    );
    assert_eq!(
        norm_en("This is not even a date.It's just two people."),
        "This is not even a date.It's just two people."
    );

    // FR
    assert_eq!(
        normalize("Versez un acompte de 250 € d'ici le 15/11/2026 pour bloquer la chambre 201.", "fr"),
        "Versez un acompte de deux cent cinquante euros d'ici le quinze novembre deux mille vingt-six pour bloquer la chambre deux cent un."
    );
    assert_eq!(
        normalize("Sa ligne directe est le +33 6 77 90 04 56.", "fr"),
        "Sa ligne directe est le plus trois trois, six, sept sept, neuf zéro, zéro quatre, cinq six."
    );
    assert_eq!(
        normalize("Le TGV part à 14:30 de la voie 3 et met 2 h 15.", "fr"),
        "Le T G V part à quatorze heures trente de la voie trois et met deux heures quinze."
    );
    assert_eq!(
        normalize("Le colis pèse 2,4 kg et coûte 12,50 € à envoyer.", "fr"),
        "Le colis pèse deux virgule quatre kilogrammes et coûte douze euros cinquante à envoyer."
    );

    // ES
    assert_eq!(
        normalize("El pedido 48213907 se envía el 14/03 y llega en 3-5 días.", "es"),
        "El pedido cuatro ocho dos uno tres nueve cero siete se envía el catorce de marzo y llega en tres a cinco días."
    );
    assert_eq!(
        normalize("El paquete pesa 2,4 kg y su envío cuesta 12,50 €.", "es"),
        "El paquete pesa dos coma cuatro kilogramos y su envío cuesta doce euros con cincuenta."
    );
    assert_eq!(
        normalize("El tren sale a las 14:30 del andén 3 y tarda 2 h 15.", "es"),
        "El tren sale a las catorce treinta del andén tres y tarda dos horas quince."
    );

    // PT
    assert_eq!(
        normalize("Seu modelo de 6,1 polegadas custa R$ 4.999, ou R$ 208,29 por mês.", "pt"),
        "Seu modelo de seis vírgula um polegadas custa quatro mil novecentos e noventa e nove reais, ou duzentos e oito reais e vinte e nove centavos por mês."
    );
    assert_eq!(
        normalize("O pacote pesa 2,4 kg e o envio custa R$ 12,50.", "pt"),
        "O pacote pesa dois vírgula quatro quilogramas e o envio custa doze reais e cinquenta centavos."
    );
    assert_eq!(
        normalize("O trem sai às 14:30 da plataforma 3 e leva 2h15.", "pt"),
        "O trem sai às quatorze e trinta da plataforma três e leva duas horas e quinze."
    );

    // DE
    assert_eq!(
        normalize("Der Zug fährt um 14:30 Uhr von Gleis 3 ab und braucht 2 Std. 15 Min.", "de"),
        "Der Zug fährt um vierzehn Uhr dreißig von Gleis drei ab und braucht zwei Stunden fünfzehn Minuten"
    );
    assert_eq!(
        normalize("Leisten Sie bis zum 15.11.2026 eine Anzahlung von 250 €, um Zimmer 201 zu reservieren.", "de"),
        "Leisten Sie bis zum fünfzehnten November zweitausendsechsundzwanzig eine Anzahlung von zweihundertfünfzig Euro, um Zimmer zweihunderteins zu reservieren."
    );
    assert_eq!(
        normalize(
            "Heute Nacht sinkt die Temperatur auf −12 °C, also deck die Pflanzen ab.",
            "de"
        ),
        "Heute Nacht sinkt die Temperatur auf minus zwölf Grad Celsius, also deck die Pflanzen ab."
    );
    assert_eq!(
        normalize(
            "Tisch Nr. 7 ist für den 22. Februar um 20:00 Uhr reserviert.",
            "de"
        ),
        "Tisch Nummer sieben ist für den zweiundzwanzigsten Februar um zwanzig Uhr reserviert."
    );
}

#[test]
fn czech_issue_3_normalization() {
    let cs = |s: &str| normalize(s, "cs");

    assert_eq!(cs("Rohlík za 5,30 Kč"), "Rohlík za pět korun třicet");
    assert_eq!(cs("Káva 1 Kč"), "Káva jedna koruna");
    assert_eq!(cs("Zbývají 2 Kč"), "Zbývají dvě koruny");
    assert_eq!(cs("Cena 499,-"), "Cena čtyři sta devadesát devět korun");
    assert_eq!(
        cs("Celkem 1 234,50 Kč"),
        "Celkem tisíc dvě stě třicet čtyři korun padesát"
    );
    assert_eq!(
        cs("Stojí 19,99 €"),
        "Stojí devatenáct eur devadesát devět centů"
    );
    assert_eq!(cs("Dluh 2,5 mld. Kč"), "Dluh dvě a půl miliardy korun");
    assert_eq!(cs("Zisk 3 mil. $"), "Zisk tři miliony dolarů");
    assert_eq!(
        cs("Proud za 4,90 Kč/kWh"),
        "Proud za čtyři koruny devadesát za kilowatthodinu"
    );

    assert_eq!(cs("5% šance"), "pětiprocentní šance");
    assert_eq!(cs("Šance 37 %"), "Šance třicet sedm procent");
    assert_eq!(cs("S 20% slevou"), "S dvacetiprocentní slevou");
    assert_eq!(cs("Růst o 1,5 %"), "Růst o jedna celá pět procenta");
    assert_eq!(cs("Úrok 0,25 %"), "Úrok nula celá dvacet pět procenta");
    assert_eq!(cs("Sleva 10–15 %"), "Sleva deset až patnáct procent");
    assert_eq!(cs("Před 100 lety"), "Před sto lety");

    assert_eq!(cs("Voda 57 °C"), "Voda padesát sedm stupňů Celsia");
    assert_eq!(cs("Venku −3 °C"), "Venku minus tři stupně Celsia");
    assert_eq!(cs("Úhel 360°"), "Úhel tři sta šedesát stupňů");
    assert_eq!(cs("20m bazén"), "dvacetimetrový bazén");
    assert_eq!(cs("Hloubka 20 m"), "Hloubka dvacet metrů");
    assert_eq!(cs("Jel 130 km/h"), "Jel sto třicet kilometrů v hodině");
    assert_eq!(
        cs("Zrychlení 10 m/s²"),
        "Zrychlení deset metrů za sekundu na druhou"
    );
    assert_eq!(cs("Byt 54 m²"), "Byt padesát čtyři metrů čtverečních");
    assert_eq!(cs("Písek, 2 m³"), "Písek, dva metry krychlové");
    assert_eq!(cs("1,5 l mléka"), "jeden a půl litru mléka");
    assert_eq!(cs("½ lžičky soli"), "půl lžičky soli");
    assert_eq!(cs("12V baterie"), "dvanáctivoltová baterie");
    assert_eq!(cs("Baterie 5 kWh"), "Baterie pět kilowatthodin");
    assert_eq!(cs("16GB paměť"), "šestnáctigigabajtová paměť");

    assert_eq!(cs("Sraz v 8:05"), "Sraz v osm nula pět");
    assert_eq!(cs("Oběd ve 12:30"), "Oběd ve dvanáct třicet");
    assert_eq!(cs("Otevřeno 8–16 h"), "Otevřeno od osmi do šestnácti hodin");
    assert_eq!(cs("Trvá 1 h 20 min"), "Trvá jednu hodinu dvacet minut");
    assert_eq!(
        cs("Dne 1. 5. 2024"),
        "Dne prvního května dva tisíce dvacet čtyři"
    );
    assert_eq!(cs("Od 3. do 7. 6."), "Od třetího do sedmého června");
    assert_eq!(cs("V roce 1989"), "V roce devatenáct set osmdesát devět");
    assert_eq!(cs("V 90. letech"), "V devadesátých letech");
    assert_eq!(
        cs("V 1. pol. 19. stol."),
        "V první polovině devatenáctého století"
    );
    assert_eq!(cs("Podpora 24/7"), "Podpora dvacet čtyři sedm");
    assert_eq!(
        cs("10. tohoto měsíce mezi 2. a 4. hodinou"),
        "desátého tohoto měsíce mezi druhou a čtvrtou hodinou"
    );

    assert_eq!(cs("S 5 lidmi"), "S pěti lidmi");
    assert_eq!(cs("Ke 3 domům"), "Ke třem domům");
    assert_eq!(cs("Bez 2 bodů"), "Bez dvou bodů");
    assert_eq!(cs("Se 40 dětmi"), "Se čtyřiceti dětmi");
    assert_eq!(cs("O 2 ženách"), "O dvou ženách");
    assert_eq!(cs("Na 1. místě"), "Na prvním místě");
    assert_eq!(cs("Za Karla IV."), "Za Karla Čtvrtého");
    assert_eq!(cs("2. světová válka"), "druhá světová válka");
    assert_eq!(cs("3× denně"), "třikrát denně");
    assert_eq!(cs("2,5× denně"), "dvaapůlkrát denně");
    assert_eq!(cs("1 z 5 lidí"), "jeden z pěti lidí");

    assert_eq!(cs("πr² = 5"), "pí er na druhou se rovná pěti");
    assert_eq!(cs("2 + 3 = 5"), "dva plus tři se rovná pěti");
    assert_eq!(cs("6 : 2 = 3"), "šest děleno dvěma se rovná třem");
    assert_eq!(cs("√16 = 4"), "odmocnina ze šestnácti se rovná čtyřem");
    assert_eq!(cs("x ≥ 3"), "iks je větší nebo rovno třem");
    assert_eq!(cs("10⁻³"), "deset na minus třetí");
    assert_eq!(cs("π ≈ 3,14"), "pí je přibližně tři celé čtrnáct");
    assert_eq!(cs("¾ lidí"), "tři čtvrtiny lidí");
    assert_eq!(cs("Odchylka ±2 mm"), "Odchylka plus minus dva milimetry");
    assert_eq!(cs("Mapa 1 : 50 000"), "Mapa jedna ku padesáti tisícům");
    assert_eq!(cs("Vyhráli 3:2"), "Vyhráli tři dva");

    assert_eq!(
        cs("Tel. 777 123 456"),
        "telefon sedm set sedmdesát sedm, sto dvacet tři, čtyři sta padesát šest"
    );
    assert_eq!(cs("PSČ 110 00"), "pé es čé sto deset nula nula");
    assert_eq!(cs("Dlouhá 12/5"), "Dlouhá dvanáct lomeno pět");
    assert_eq!(cs("§ 12 odst. 3"), "paragraf dvanáct, odstavec tři");
    assert_eq!(cs("Byt 3+kk"), "Byt tři plus ká ká");
    assert_eq!(cs("Papír A4"), "Papír á čtyři");
    assert_eq!(cs("Po D1"), "Po dé jedna");
    assert_eq!(cs("Verze 2.1.3"), "Verze dva tečka jedna tečka tři");
    assert_eq!(cs("Emise CO₂"), "Emise cé ó dvě");
    assert_eq!(cs("Vzorec H₂O"), "Vzorec há dvě ó");
    assert_eq!(cs("Síť 5G"), "Síť pět gé");
    assert_eq!(cs("3D tisk"), "tři dé tisk");
    assert_eq!(cs("info@firma.cz"), "info zavináč firma tečka cé zet");
    assert_eq!(cs("Ovoce, např. jablka"), "Ovoce, například jablka");
    assert_eq!(cs("Tzv. chyba č. 5"), "Takzvaná chyba číslo pět");
}

#[test]
fn mandarin_and_cantonese_normalization() {
    let nzh = |s: &str| normalize(s, "zh");
    let nyue = |s: &str| normalize(s, "yue");

    assert_eq!(
        nzh("So, it's not as tall as Taipei 101, 高度435公尺。"),
        "So, it's not as tall as Taipei 101, 高度四百三十五公尺。"
    );
    assert_eq!(
        nzh("2020-2025年代码042122"),
        "二零二零到二零二五年代码零四二一二二"
    );
    assert_eq!(nzh("2026/05/12 14:30"), "二零二六年五月十二日 十四点三十分");
    assert_eq!(nzh("09:05和09:00"), "九点零五分和九点整");
    assert_eq!(nzh("-5°C到25℃"), "零下五摄氏度到二十五摄氏度");
    assert_eq!(nzh("¥1,200和$50和HK$100"), "一千二百元和五十美元和一百港元");
    assert_eq!(
        nzh("120km/h和50kg和10cm"),
        "一百二十公里每小时和五十公斤和十厘米"
    );
    assert_eq!(
        nzh("15%-20%和-3.5%"),
        "百分之十五到百分之二十和负百分之三点五"
    );
    assert_eq!(nzh("占比1/3，共10-20人"), "占比三分之一，共十到二十人");
    assert_eq!(
        nzh("我有2个苹果，第2个很大，共12个"),
        "我有两个苹果，第二个很大，共十二个"
    );
    assert_eq!(
        nyue("展覽吸引咗300幾間參展商，包括11個國家。"),
        "展覽吸引咗三百幾間參展商，包括十一個國家。"
    );
    assert_eq!(
        nyue("仲會鼓勵員工多d搭公共交通工具，快D出發！"),
        "仲會鼓勵員工多啲搭公共交通工具，快啲出發！"
    );
    assert_eq!(
        nyue("有2個選擇，第2個平d，收HK$1,500，跌-2.5%。"),
        "有兩個選擇，第二個平啲，收一千五百港元，跌負百分之二點五。"
    );
    assert_eq!(nyue("3D電影同HD電視"), "3D電影同HD電視");
    assert_eq!(nzh("10⁻¹²"), "十的负十二次方");
    assert_eq!(nzh("数值为1.5×10⁻¹²瓦"), "数值为一点五乘以十的负十二次方瓦");
    assert_eq!(nzh("面积54m²，体积2m³"), "面积五十四平方米，体积两立方米");
    assert_eq!(nyue("10⁻¹²同10⁶"), "十的負十二次方同十的六次方");
}

#[test]
fn superscript_powers_across_languages() {
    assert_eq!(
        norm_en("10⁻¹² and 10⁶ and 2³"),
        "ten to the negative twelve and ten to the power of six and two cubed"
    );
    assert_eq!(
        normalize_with(
            "10⁻¹²",
            "en",
            &NormalizeOptions {
                variety: Some("en-GB"),
                ..Default::default()
            }
        ),
        "ten to the minus twelve"
    );
    assert_eq!(
        normalize("10⁻¹² et 2³", "fr"),
        "dix puissance moins douze et deux au cube"
    );
    assert_eq!(
        normalize("10⁻¹² y 2²", "es"),
        "diez a la menos doce y dos al cuadrado"
    );
    assert_eq!(
        normalize("10⁻¹² e 2³", "pt"),
        "dez elevado a menos doze e dois ao cubo"
    );
    assert_eq!(
        normalize("10⁻¹² und 10⁶", "de"),
        "zehn hoch minus zwölf und zehn hoch sechs"
    );
    assert_eq!(normalize("10⁻¹²", "cs"), "deset na minus dvanáctou");
}

#[test]
fn italian_russian_arabic_thai_normalization() {
    let it = |s: &str| normalize(s, "it");
    assert_eq!(
        it("21, 23, 28, 180, 2026"),
        "ventuno, ventitré, ventotto, centottanta, duemila ventisei"
    );
    assert_eq!(
        it("Il pacco pesa 2,4 kg e costa 12,50 €."),
        "Il pacco pesa due virgola quattro chilogrammi e costa dodici euro e cinquanta."
    );
    assert_eq!(
        it("Sconto del 50%, velocità 120 km/h, −12 °C alle 14:30."),
        "Sconto del cinquanta per cento, velocità centoventi chilometri all'ora, meno dodici gradi Celsius alle quattordici e trenta."
    );
    assert_eq!(
        it("10⁻¹² e 54 m²"),
        "dieci alla meno dodici e cinquantaquattro metri quadrati"
    );

    let ru = |s: &str| normalize(s, "ru");
    assert_eq!(
        ru("Цена 199 ₽, вес 2,5 кг, скорость 120 км/ч."),
        "Цена сто девяносто девять рублей, вес две целых пять десятых килограмма, скорость сто двадцать километров в час."
    );
    assert_eq!(
        ru("1%, 2%, 5%, 1,5%, −12 °C в 14:30."),
        "один процент, два процента, пять процентов, одна целая пять десятых процента, минус двенадцать градусов Цельсия в четырнадцать часов тридцать минут."
    );
    assert_eq!(
        ru("1 250 рублей и 2 000 метров, 10⁻¹²"),
        "одна тысяча двести пятьдесят рублей и две тысячи метров, десять в степени минус двенадцать"
    );

    let ar = |s: &str| normalize(s, "ar");
    assert_eq!(
        ar("23 و199 و2026"),
        "ثلاثة وعشرون ومئة وتسعة وتسعون وألفان وستة وعشرون"
    );
    assert_eq!(
        ar("٥٠٪ و٣٫١٤ و١٩٩"),
        "خمسون بالمئة وثلاثة فاصلة أربعة عشر ومئة وتسعة وتسعون"
    );
    assert_eq!(
        ar("درجة الحرارة 25°C و10⁻¹²"),
        "درجة الحرارة خمسة وعشرون درجة مئوية وعشرة أس سالب اثنا عشر"
    );

    let th = |s: &str| normalize(s, "th");
    assert_eq!(th("ราคา 199 บาท"), "ราคา หนึ่งร้อยเก้าสิบเก้าบาท");
    assert_eq!(th("ราคา ๑๙๙ บาท"), "ราคา หนึ่งร้อยเก้าสิบเก้าบาท");
    assert_eq!(
        th("฿199.50 และ 1,201 บาท"),
        "หนึ่งร้อยเก้าสิบเก้าบาทห้าสิบสตางค์ และ หนึ่งพันสองร้อยเอ็ดบาท"
    );
    assert_eq!(
        th("10, 11, 20, 21, 101, 33.3%, 25°C, 14:30 น."),
        "สิบ, สิบเอ็ด, ยี่สิบ, ยี่สิบเอ็ด, หนึ่งร้อยเอ็ด, สามสิบสามจุดสามเปอร์เซ็นต์, ยี่สิบห้าองศาเซลเซียส, สิบสี่นาฬิกาสามสิบนาที"
    );
    assert_eq!(th("10⁻¹² และ 3D"), "สิบยกกำลังลบสิบสอง และ 3D");
}

#[test]
fn tier1_ja_ko_hi_uk_fa_normalization() {
    // Japanese (ja)
    let ja = |s: &str| normalize(s, "ja");
    assert_eq!(
        ja("価格は199円、割引50%、14:30。"),
        "価格は百九十九円、割引五十パーセント、十四時三十分。"
    );
    assert_eq!(
        ja("2026/05/12 気温−5°C 1.5×10⁻¹² 3D"),
        "二千二十六年五月十二日 気温マイナス五度 一点五掛ける十のマイナス十二乗 3D"
    );

    // Korean (ko)
    let ko = |s: &str| normalize(s, "ko");
    assert_eq!(
        ko("가격은 19,900원이고 50% 할인입니다."),
        "가격은 만구천구백 원이고 오십 퍼센트 할인입니다."
    );
    assert_eq!(
        ko("6월과 10월, 14:30, 1개, 2명, −5°C, 10⁻¹²"),
        "유월과 시월, 열네 시 삼십 분, 한 개, 두 명, 영하 오 도, 십의 마이너스 십이제곱"
    );

    // Hindi (hi)
    let hi = |s: &str| normalize(s, "hi");
    assert_eq!(
        hi("३०% और ₹1,25,000 और 199"),
        "तीस प्रतिशत और एक लाख पच्चीस हज़ार रुपये और एक सौ निन्यानवे"
    );
    assert_eq!(
        hi("10⁻¹² और 25°C और 14:30"),
        "दस की घात ऋण बारह और पच्चीस डिग्री सेल्सियस और चौदह बजकर तीस मिनट"
    );

    // Ukrainian (uk)
    let uk = |s: &str| normalize(s, "uk");
    assert_eq!(
        uk("Ціна 199 грн, 2 000 км, 50%, 10⁻¹²"),
        "Ціна сто дев'яносто дев'ять гривень, дві тисячі кілометрів, п'ятдесят відсотків, десять у степені мінус дванадцять"
    );

    // Persian (fa)
    let fa = |s: &str| normalize(s, "fa");
    assert_eq!(
        fa("۵۰٪ و ۱۹۹ و ۳٫۱۴"),
        "پنجاه درصد و صد و نود و نه و سه ممیز چهارده"
    );
    assert_eq!(
        fa("دما 25°C و 10⁻¹²"),
        "دما بیست و پنج درجه سانتی‌گراد و ده به توان منفی دوازده"
    );
}

#[test]
fn tier2_nl_sv_tr_id_vi_normalization() {
    // Dutch (nl)
    let nl = |s: &str| normalize(s, "nl");
    assert_eq!(
        nl("21, 22, 23 en €12,50 bij 50%"),
        "eenentwintig, tweeëntwintig, drieëntwintig en twaalf euro vijftig bij vijftig procent"
    );
    assert_eq!(
        nl("14:30 met 10⁻¹²"),
        "veertien uur dertig met tien tot de macht min twaalf"
    );

    // Swedish (sv)
    let sv = |s: &str| normalize(s, "sv");
    assert_eq!(sv("Pris 199 kr, 50%, −12 °C, 10⁻¹²"), "Pris ett hundra nittionio kronor, femtio procent, minus tolv grader Celsius, tio upphöjt till minus tolv");

    // Turkish (tr) — both prefix %50 and postfix 50%
    let tr = |s: &str| normalize(s, "tr");
    assert_eq!(
        tr("%50 indirim, 199 TL ve 25% artış"),
        "yüzde elli indirim, yüz doksan dokuz lira ve yüzde yirmi beş artış"
    );
    assert_eq!(
        tr("10⁻¹² ve 120 km/h"),
        "on üzeri eksi on iki ve yüz yirmi kilometre bölü saat"
    );

    // Indonesian (id)
    let id = |s: &str| normalize(s, "id");
    assert_eq!(
        id("Harga Rp 1.199 dan diskon 50%"),
        "Harga seribu seratus sembilan puluh sembilan rupiah dan diskon lima puluh persen"
    );
    assert_eq!(
        id("10⁻¹² pada 25°C"),
        "sepuluh pangkat minus dua belas pada dua puluh lima derajat Celsius"
    );

    // Vietnamese (vi)
    let vi = |s: &str| normalize(s, "vi");
    assert_eq!(vi("21, 25, 105, 50% và 199₫"), "hai mươi mốt, hai mươi lăm, một trăm linh năm, năm mươi phần trăm và một trăm chín mươi chín đồng");
    assert_eq!(
        vi("10⁻¹² lúc 14:30"),
        "mười mũ âm mười hai lúc mười bốn giờ ba mươi phút"
    );
}

#[test]
fn tier3_pl_bn_ur_normalization() {
    // Polish (pl)
    let pl = |s: &str| normalize(s, "pl");
    assert_eq!(pl("1 zł, 2 zł, 21 zł, 50%, 10⁻¹²"), "jeden złoty, dwa złote, dwadzieścia jeden złotych, pięćdziesiąt procent, dziesięć do potęgi minus dwanaście");

    // Bengali (bn)
    let bn = |s: &str| normalize(s, "bn");
    assert_eq!(
        bn("৩০% এবং ৳199 এবং 10⁻¹²"),
        "ত্রিশ শতাংশ এবং এক শত নিরানব্বই টাকা এবং দশ এর ঘাত মাইনাস বারো"
    );

    // Urdu (ur)
    let ur = |s: &str| normalize(s, "ur");
    assert_eq!(
        ur("۵۰٪ اور 199 اور 10⁻¹²"),
        "پچاس فیصد اور ایک سو ننانوے اور دس کی طاقت منفی بارہ"
    );
}

#[test]
fn standalone_options_and_supported_languages() {
    assert_eq!(pokka_text::SUPPORTED_LANGUAGES.len(), 25);
    assert!(is_supported_language("en"));
    assert!(is_supported_language("hi"));
    assert!(is_supported_language("ja"));
    assert!(!is_supported_language("el"));
    assert_eq!(normalize("٣٠%", "el"), "٣٠%");

    let ssml = Regex::new(r"<[^>]+>").unwrap();
    let opts = NormalizeOptions {
        variety: Some("en-US"),
        preserve_patterns: &[&ssml],
        ..Default::default()
    };
    assert_eq!(
        normalize_with(r#"Wait <break time="500ms"/> for $2.50."#, "en", &opts),
        r#"Wait <break time="500ms"/> for two dollars and fifty cents."#
    );
}

#[test]
fn spanish_issue6_edge_cases() {
    let es = |s: &str| normalize(s, "es");

    // No duplicate "horas horas" when "horas" follows HH:00
    assert_eq!(
        es("La conferencia comienza a las 14:00 horas."),
        "La conferencia comienza a las catorce horas."
    );
    assert_eq!(
        es("La conferencia comienza a las 14:00."),
        "La conferencia comienza a las catorce horas."
    );

    // Dot decimals & LatAm / US number separators
    assert_eq!(
        es("El total es $1,250.50 en efectivo."),
        "El total es mil doscientos cincuenta dólares con cincuenta en efectivo."
    );
    assert_eq!(
        es("El número pi vale aproximadamente 3.14."),
        "El número pi vale aproximadamente tres punto catorce."
    );
    assert_eq!(
        es("Vendimos 281,001 boletos esta temporada."),
        "Vendimos doscientos ochenta y un mil un boletos esta temporada."
    );

    // Apocopated ordinals 1.er / 3.er
    assert_eq!(
        es("Terminó en 1.er lugar y su amigo en 3.er lugar."),
        "Terminó en primer lugar y su amigo en tercer lugar."
    );

    // Symbols ≈ and &
    assert_eq!(
        es("El trayecto toma ≈ 50 minutos en metro."),
        "El trayecto toma aproximadamente cincuenta minutos en metro."
    );
    assert_eq!(
        es("La tienda A & B abre los sábados."),
        "La tienda A y B abre los sábados."
    );

    // Masculine apocopation (uno -> un before nouns)
    assert_eq!(
        es("Cuesta 281 dólares."),
        "Cuesta doscientos ochenta y un dólares."
    );
    assert_eq!(
        es("Cuesta 281001 dólares."),
        "Cuesta doscientos ochenta y un mil un dólares."
    );
    assert_eq!(
        es("Mi hermana cumple 31 años mañana."),
        "Mi hermana cumple treinta y un años mañana."
    );
    // Do not apocopate before prepositions or feminine nouns
    assert_eq!(es("El 31 de diciembre."), "El treinta y uno de diciembre.");

    // Currencies (ISO codes & LatAm symbols)
    assert_eq!(
        es("El envío cuesta 100 USD adicionales."),
        "El envío cuesta cien dólares adicionales."
    );
    assert_eq!(
        es("El vuelo salió en 200 EUR ida y vuelta."),
        "El vuelo salió en doscientos euros ida y vuelta."
    );
    assert_eq!(
        es("El café cuesta 500 MXN por kilo."),
        "El café cuesta quinientos pesos mexicanos por kilo."
    );
    assert_eq!(
        es("El pasaje cuesta 250 COP en efectivo."),
        "El pasaje cuesta doscientos cincuenta pesos colombianos en efectivo."
    );
    assert_eq!(
        es("El boleto cuesta 350 BOB en ventanilla."),
        "El boleto cuesta trescientos cincuenta bolivianos en ventanilla."
    );
    assert_eq!(
        es("El libro cuesta Bs 120 en la librería."),
        "El libro cuesta ciento veinte bolivianos en la librería."
    );
    assert_eq!(
        es("El almuerzo cuesta Bs. 45.50 por persona."),
        "El almuerzo cuesta cuarenta y cinco bolivianos con cincuenta por persona."
    );

    // Spanish abbreviations & time suffixes
    assert_eq!(
        es("El vuelo despega a las 9:30 a.m. en punto."),
        "El vuelo despega a las nueve treinta de la mañana en punto."
    );
    assert_eq!(
        es("El trayecto en coche dura unas 3 h."),
        "El trayecto en coche dura unas tres horas."
    );
    assert_eq!(
        es("La oficina del Lic. Torres queda en la Av. Reforma."),
        "La oficina del Licenciado Torres queda en la Avenida Reforma."
    );
    assert_eq!(
        es("El paquete llegó ayer desde EE. UU."),
        "El paquete llegó ayer desde Estados Unidos."
    );

    // Fractions & slash units
    assert_eq!(
        es("Usa una velocidad de 1/125 s para media Luna."),
        "Usa una velocidad de uno sobre ciento veinticinco segundos para media Luna."
    );
    assert_eq!(
        es("Empieza con ISO 100, apertura f/8 y velocidad de 1/250 s para Luna llena."),
        "Empieza con ISO cien, apertura efe ocho y velocidad de uno sobre doscientos cincuenta segundos para Luna llena."
    );
}
