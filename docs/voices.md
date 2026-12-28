# Voices and cloning

Pokka comes with 40 voices, and Pokka Mini with 30 of them. You can also clone a voice from a short recording.

## Use a built-in voice

```python
wav, info = tts.generate("Good evening.", lang="en", voice="en-gb-m2", variety="en-GB")
```

If you don't choose a voice, Pokka uses the default for the language. Any voice can speak any language your model supports, so `voice="en-us-m"` with `lang="fr"` gives you that speaker in French.

`tts.list_voices()` returns every voice ID, and `tts.voice_info("en-gb-m2")` returns the details of one.

## Clone a voice

```python
voice = tts.encode_voice("my_voice.wav")

wav, info = tts.generate("Now it sounds like me.", lang="en", voice=voice)
wav_fr, info = tts.generate("Et maintenant, je parle français.", lang="fr", voice=voice)
```

You don't need a transcript of the recording. Only clone someone's voice if you have their permission.

### Record a good clip

- **Use 5–10 seconds of speech (up to 30 s uploads).** Pokka trims silence and long pauses with voice-activity detection and packs up to 10 seconds of active speech (`max_seconds=10.0`). Longer clips give steadier voice fidelity than 3-second snippets.
- **Record one person in a quiet room.** Noise and echo carry over into the new voice.
- **Speak the way you want Pokka to sound.** It copies pace and tone as well as the voice.
- **Save it as WAV, FLAC, MP3 or OGG.** Phone recordings are often `.m4a`, which Pokka can't open. Convert those first:

```bash
ffmpeg -i my_voice.m4a my_voice.wav
```

### Save a cloned voice

Save the encoded voice to skip the recording next time:

```python
import numpy as np

np.save("my_voice.npy", tts.encode_voice("my_voice.wav"))
wav, info = tts.generate("Same voice, no recording.", lang="en", voice="my_voice.npy")
```

The file is a few kilobytes, and works on the command line with `-v my_voice.npy`. Saved voices work with both models, including the `web` variant.

## All voices

"Both" means the voice comes with Pokka and Pokka Mini.

| Voice | Description | Models | License |
|---|---|---|---|
| `en-us-f` | English (US), Female (Kyutai 3973) | Both | CC0-1.0 |
| `en-us-f2` | English (US), Female 2 (VCTK p339) | Both | CC-BY-4.0 |
| `en-us-m` | English (US), Male (LibriSpeech 5105) | Both | CC-BY-4.0 |
| `en-us-m2` | English (US/CA), Male 2 (VCTK p363) | Both | CC-BY-4.0 |
| `en-gb-m` | English (UK), Male (VCTK p226) | Both | CC-BY-4.0 |
| `en-gb-f` | English (UK), Female (VCTK p229) | Both | CC-BY-4.0 |
| `en-gb-m2` | English (UK), Male 2 (Stuart Bell) | Both | CC0-1.0 |
| `en-gb-m3` | English (UK), Male 3 (Hi-Fi TTS 9017) | Both | CC-BY-4.0 |
| `en-au-m` | English (AU), Male (VCTK p374) | Both | CC-BY-4.0 |
| `en-intl-f` | English (Intl), Female (Kyutai 4b70) | Both | CC0-1.0 |
| `en-intl-m` | English (Intl), Male (Kyutai Jeffrey) | Both | CC0-1.0 |
| `fr` | French, Female (SIWIS) | Both | CC-BY-4.0 |
| `de` | German, Male (Thorsten) | Both | CC-BY-4.0 |
| `es` | Spanish, Female (FLEURS-R 1540) | Both | CC-BY-4.0 |
| `es-m` | Spanish, Male (FLEURS-R 1551) | Both | CC-BY-4.0 |
| `it` | Italian, Female (FLEURS-R 1587) | Both | CC-BY-4.0 |
| `pt` | Portuguese, Male (FLEURS-R 1516) | Both | CC-BY-4.0 |
| `ru` | Russian, Male (FLEURS-R 1564) | Both | CC-BY-4.0 |
| `ru-f` | Russian, Female (FLEURS-R 1597) | Both | CC-BY-4.0 |
| `ar` | Arabic, Female (FLEURS-R 1555, Egyptian speaker) | Both | CC-BY-4.0 |
| `zh` | Mandarin, Female (AISHELL-3) | Both | Apache-2.0 |
| `ja` | Japanese, Male (FLEURS-R 1615) | Both | CC-BY-4.0 |
| `ja-f` | Japanese, Female (Lux 96kHz Studio) | Both | CC-BY-4.0 |
| `ko` | Korean, Male (FLEURS-R 1574) | Both | CC-BY-4.0 |
| `ko-f` | Korean, Female (FLEURS-R 1572) | Both | CC-BY-4.0 |
| `hi` | Hindi, Female (SYSPIN) | Both | CC-BY-4.0 |
| `hi-m` | Hindi, Male (SYSPIN) | Both | CC-BY-4.0 |
| `cs` | Czech, Female (Audiobooks b02) | Both | CC-BY-4.0 |
| `uk` | Ukrainian, Female (OpenTTS) | Both | Apache-2.0 |
| `fa` | Persian, Female (Mana-TTS) | Both | CC0-1.0 |
| `tr` | Turkish, Male (FLEURS-R 1571) | Pokka only | CC-BY-4.0 |
| `id` | Indonesian, Male (FLEURS-R 1792) | Pokka only | CC-BY-4.0 |
| `pl` | Polish, Male (FLEURS-R 1634) | Pokka only | CC-BY-4.0 |
| `nl` | Dutch, Male (FLEURS-R 1597) | Pokka only | CC-BY-4.0 |
| `vi` | Vietnamese, Male (FLEURS-R 1559) | Pokka only | CC-BY-4.0 |
| `yue` | Cantonese, Male (FLEURS-R 1608) | Pokka only | CC-BY-4.0 |
| `sv` | Swedish, Male (FLEURS-R 1597) | Pokka only | CC-BY-4.0 |
| `ur` | Urdu, Female (FLEURS-R 1594) | Pokka only | CC-BY-4.0 |
| `th` | Thai, Female (FLEURS-R 1522) | Pokka only | CC-BY-4.0 |
| `bn` | Bengali, Female (Rasa) | Pokka only | CC-BY-4.0 |

All of them come from recordings of real people, shared under licenses that allow commercial use. CC-BY-4.0 voices need a credit: copy the wording from [Voice attribution](voice-attribution.md).
