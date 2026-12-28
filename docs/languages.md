# Languages

Pokka speaks 25 languages, and Pokka Mini speaks 15 of them. Set the language with `lang` in Python or `--lang` on the command line.

| Language | Code | Models | Default voice |
|---|---|---|---|
| Arabic | `ar` | Both | `ar` |
| Bengali | `bn` | Pokka only | `bn` |
| Cantonese | `yue` | Pokka only | `yue` |
| Czech | `cs` | Both | `cs` |
| Dutch | `nl` | Pokka only | `nl` |
| English | `en` | Both | `en-us-f` |
| French | `fr` | Both | `fr` |
| German | `de` | Both | `de` |
| Hindi | `hi` | Both | `hi` |
| Indonesian | `id` | Pokka only | `id` |
| Italian | `it` | Both | `it` |
| Japanese | `ja` | Both | `ja` |
| Korean | `ko` | Both | `ko` |
| Mandarin Chinese | `zh` | Both | `zh` |
| Persian | `fa` | Both | `fa` |
| Polish | `pl` | Pokka only | `pl` |
| Portuguese | `pt` | Both | `pt` |
| Russian | `ru` | Both | `ru` |
| Spanish | `es` | Both | `es` |
| Swedish | `sv` | Pokka only | `sv` |
| Thai | `th` | Pokka only | `th` |
| Turkish | `tr` | Pokka only | `tr` |
| Ukrainian | `uk` | Both | `uk` |
| Urdu | `ur` | Pokka only | `ur` |
| Vietnamese | `vi` | Pokka only | `vi` |

You can compare the languages by ear and by error rate on the [benchmarks page](https://pokka.bgub.dev/benchmarks).

## Accents and dialects

Set an accent with `variety`, alongside the language:

```python
wav, info = tts.generate("Shall we take the lift?", lang="en", variety="en-GB")
```

| Language | Varieties |
|---|---|
| English | `en-US`, `en-GB`, `en-AU` |
| Portuguese | `pt-BR` (Brazil), `pt-PT` (Portugal) |
| Arabic | `ar-MSA` (Modern Standard), `ar-EG` (Egyptian), `ar-LEV` (Levantine), `ar-GLF` (Gulf), `ar-MAG` (Maghrebi) |

`variety` changes pronunciation. The voice you choose has an accent of its own, so match the two: `en-gb-m2` with `en-GB`, for example. In English, if you set `variety` without a voice, Pokka picks a matching one.

## Arabic

When `lang="ar"` is used without `variety`, Pokka defaults to `ar-MSA` (Modern Standard Arabic). The built-in `ar` voice comes from an Egyptian FLEURS-R speaker (`ar_eg`), so it may pronounce `ج` as Egyptian `[g]` even under `ar-MSA`; for strict MSA phonology, clone an MSA speaker.

For undiacritized MSA text, you can pass an external diacritizer (such as CATT or Mishkal) via `PokkaTTS.from_pretrained(..., ar_diacritizer=fn)`. It runs automatically on undiacritized `ar-MSA` text while leaving user-supplied diacritics and dialect varieties (`ar-EG`, `ar-LEV`, `ar-GLF`, `ar-MAG`) untouched.

## Automatic detection

`lang="auto"` detects the language from the text using Unicode scripts and word/trigram frequency profiles (via `intone`). It works well on full sentences, and falls back to English when very short or ambiguous text doesn't clearly match a language. Set the language yourself when you know it.

Pokka reads each request in one language. For text that switches between languages, generate each part separately and use the same voice.

## Japanese

Japanese needs an extra pronunciation package:

```bash
pip install "pokka-tts[cjk]"
```

Every other language works without extras.
