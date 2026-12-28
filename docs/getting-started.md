# Get started

Pokka turns text into speech on your own machine. It speaks 25 languages, streams audio as it's generated, and can copy a voice from a 5–10 second recording.

## Install

You need Python 3.12 or newer on an Apple Silicon Mac, Linux (x86_64 or arm64) or 64-bit Windows.

```bash
pip install pokka-tts
```

For Japanese, install the extra pronunciation package too:

```bash
pip install "pokka-tts[cjk]"
```

## Make your first clip

```bash
pokka --lang en "Hello from my own computer." -o hello.wav
```

The first run downloads the model (497 MB). After that, Pokka works offline.

The same thing in Python:

```python
import soundfile as sf
from pokka import PokkaTTS

tts = PokkaTTS.from_pretrained("bgub/pokka")
wav, info = tts.generate("Hello from my own computer.", lang="en")
sf.write("hello.wav", wav, tts.SAMPLE_RATE)
```

## Choose a model

| | Pokka | Pokka Mini |
|---|---|---|
| Languages | 25 | 15 |
| Download | 497 MB | 162 MB |
| Speed on an M4 Pro GPU | 25× real time | 75× real time |
| Speed on an M4 Pro CPU | 10× real time | 40× real time |
| First audio on an M4 Pro GPU | 36 ms | 15 ms |
| Built-in voices | 40 | 30 |

Start with **Pokka** for the most natural speech and the widest choice of languages. Choose **Pokka Mini** for a smaller download, or when you run on a CPU and need the speed. Both can clone voices.

To use Mini, add `--mini` on the command line or `variant="mini"` in Python.

## What Pokka isn't for

Pokka reads text aloud in a natural, conversational way. It doesn't sing, make sound effects or follow stage directions such as `[whispering]`. English and the larger European and East Asian languages sound the most natural.

## Next steps

- [Use Pokka from Python](python.md), including streaming.
- [Use the command line](cli.md) to turn text files into audio.
- [Pick or clone a voice](voices.md).
- [Check language codes and accents](languages.md).
