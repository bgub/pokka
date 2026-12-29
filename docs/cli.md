# Command line

Installing `pokka-tts` adds the `pokka` command.

```bash
pokka --lang en "Your text here." -o speech.wav
```

Without `-o`, the audio goes to `out.wav`. An existing file with that name is replaced.

## Read a text file aloud

```bash
pokka --lang en -o chapter.wav < chapter.txt
```

Pokka splits long text at sentence breaks, so whole chapters work. You can also pipe text in from another command.

## Choose a language

```bash
pokka --lang de "Guten Morgen, wie geht es dir?" -o morgen.wav
```

If you leave out `--lang`, Pokka guesses from the text. It often gets short phrases wrong, so set the language when you know it. See [Languages](languages.md) for the codes.

## Choose a voice

```bash
pokka --list-voices
pokka --lang en -v en-gb-m2 --variety en-GB "Good evening." -o evening.wav
```

Give `-v` a recording to clone that voice instead:

```bash
pokka --lang en -v my_voice.wav "Now it sounds like me." -o me.wav
```

[Voices and cloning](voices.md) has samples of every voice and tips for recording a clip.

## Write word timestamps or subtitles

```bash
pokka --lang en "Dr. Smith spent $42.50 today." -o speech.wav --timestamps speech.srt
```

Use `.srt` or `.vtt` for subtitle cues, `.json` for per-word timestamps, or `-` to print JSON to stdout.

## Options

| Option | Default | What it does |
|---|---|---|
| `-o`, `--output` | `out.wav` | Where to save the audio. The extension sets the format: `.wav`, `.flac`, `.ogg` or `.mp3`. |
| `-l`, `--lang` | `auto` | [Language code](languages.md). |
| `-v`, `--voice` | | Voice ID, saved voice file, or a recording to clone. |
| `--variety` | | [Accent or dialect](languages.md#accents-and-dialects), such as `en-GB`. |
| `--mini` | | Use Pokka Mini. |
| `--variant` | `pokka` | `pokka`, `mini` or `web`. |
| `-m`, `--model` | `bgub/pokka` | Hugging Face repo, or a folder you've downloaded. |
| `--backend` | `auto` | `metal`, `cuda`, `wgpu` or `cpu`. |
| `--temp` | `0.25` | How much the delivery varies. Lower is steadier. |
| `--seed` | `470` | Change it for a different reading of the same text. |
| `--max-ref-seconds` | `10.0` | How much active speech (after silence trimming) to pack when cloning. |
| `--timestamps` | | Write word timestamps to a `.json`, `.srt`, or `.vtt` file (or `-` for JSON on stdout). |
| `--max-pause` | `0.6` | Cap interior dead-silence pauses within a chunk in seconds (`0` disables). |
| `--list-voices` | | List the voices and exit. |
| `--version` | | Show the version and exit. |
