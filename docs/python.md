# Python

## Load a model

```python
from pokka import PokkaTTS

tts = PokkaTTS.from_pretrained("bgub/pokka", variant="mini")
print(tts.backend)  # "metal", "wgpu" or "cpu"
```

Loading takes much longer than generating a sentence, so create one `PokkaTTS` and reuse it.

| Argument | Default | What it does |
|---|---|---|
| `path_or_repo` | `"bgub/pokka"` | A Hugging Face repo, or a folder you've already downloaded. |
| `variant` | `"pokka"` | `"pokka"`, `"mini"` or `"web"`. The web version is a smaller Mini that can't clone voices. |
| `backend` | `"auto"` | `"metal"`, `"wgpu"` or `"cpu"`. Auto tries them in that order. |
| `revision` | `None` | A specific Hugging Face revision, to pin the weights. |
| `token` | `None` | A Hugging Face token, for private repos. |
| `ar_diacritizer` | `None` | Optional `Callable[[str], str]` that adds Arabic tashkeel to undiacritized `ar-MSA` text. User-supplied diacritics and Arabic dialects are left untouched. |

## Generate audio

```python
import soundfile as sf

wav, info = tts.generate(
    "The invoice came to $1,482.50, due on Oct. 14.",
    lang="en",
    voice="en-gb-m2",
    variety="en-GB",
)
sf.write("invoice.wav", wav, tts.SAMPLE_RATE)
```

`wav` is a mono `float32` NumPy array at 24 kHz. Numbers, prices, dates and abbreviations are read out as words.

| Argument | Default | What it does |
|---|---|---|
| `text` | | Text of any length. Pokka splits long text at sentence breaks. |
| `lang` | `"en"` | A [language code](languages.md), or `"auto"` to detect it. |
| `voice` | `None` | A [voice ID](voices.md), a saved voice file, or the result of `encode_voice`. By default, Pokka picks a voice for the language. |
| `variety` | `None` | An [accent](languages.md#accents-and-dialects), such as `"en-GB"`. |
| `temp` | `0.25` | How much the delivery varies. Lower is steadier. |
| `seed` | `470` | Change it for a different reading of the same text. |
| `pause_seconds` | `0.22` | Silence added where Pokka splits the text. |
| `paragraph_pause_seconds` | `0.45` | Silence added between paragraphs. |

There is no speed setting.

`info` describes the result:

| Key | Meaning |
|---|---|
| `seconds` | Length of the audio. |
| `elapsed_s` | Time taken to generate it. |
| `rt` | Speed, as a multiple of real time. |
| `ttfa_ms` | Time to the first audio, in milliseconds. |
| `chunks` | Details for each piece of text. `hit_cap` is `True` if a piece reached its length limit before finishing. If that happens, try another `seed`. |

## Stream audio

`stream` takes the same arguments as `generate` and yields audio as it's made, so playback can start before the sentence is finished.

```python
import soundfile as sf

with sf.SoundFile("stream.wav", "w", samplerate=tts.SAMPLE_RATE, channels=1) as out:
    for samples in tts.stream("The first audio arrives before the sentence ends.", lang="en"):
        out.write(samples)
```

Each item is a `float32` array. The lengths vary, so don't assume a fixed size.

To play it through your speakers, install `sounddevice` and write to an output stream instead:

```python
import sounddevice as sd

with sd.OutputStream(samplerate=tts.SAMPLE_RATE, channels=1, dtype="float32") as speaker:
    for samples in tts.stream("You should hear this straight away.", lang="en"):
        speaker.write(samples.reshape(-1, 1))
```

## Clone a voice

```python
voice = tts.encode_voice("my_voice.wav")
wav, info = tts.generate("Now it sounds like me.", lang="en", voice=voice)
```

See [Voices and cloning](voices.md#clone-a-voice) for recording tips and how to save a voice.

## Common errors

| Error | Fix |
|---|---|
| `Invalid language 'en-GB'` | Accents go in `variety`. Use `lang="en", variety="en-GB"`. |
| `Unknown voice preset` | Check `tts.list_voices()`. Mini only includes voices for its 15 languages. |
| `Japanese synthesis requires pokka-tts[cjk]` | Run `pip install "pokka-tts[cjk]"`. |
| `Format not recognised` | The clip is a format Pokka can't open, such as `.m4a`. [Convert it to WAV](voices.md#record-a-good-clip). |
| `Missing tensor 'mimi.encoder…'` | The `web` variant can't clone voices. Use `pokka` or `mini`. |
