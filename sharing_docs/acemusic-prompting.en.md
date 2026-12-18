# ACE Music V1 Flash prompting guide (Caption / Lyrics / parameters)

**🌏 Language / 语言:** [中文](acemusic-prompting.md) · **English**

A practical summary of the official `PROMPTING.md` and this port's validation
(`acemusic_vt/contract.py`, `cli.py`): what the model actually reads, how to write the caption and
lyrics, and which settings should be passed as parameters instead of prose.
The official 200-prompt gallery lives in the clone at
`/ACE-Music-V1-Flash/acemusic/data/examples.json`.

## What the model actually reads

The LM receives this user prompt:

```text
# Caption
{your description}

# Lyric
{your lyrics, one line per phrase, leading/trailing spaces stripped}
```

wrapped in the `<|im_start|>system ... <|im_start|>user ... <|im_start|>assistant` chat template.
The model first writes a **plan** (`bpm / caption / duration / keyscale / language / timesignature`),
then optionally an ABC score, then the music tokens; everything after the plan follows the plan.
Explicit CLI/GUI values for `bpm / keyscale / timesignature / language / duration` are written into
the plan as given values (the plan is re-sampled if the model deviates), so use parameters for
anything that must be exact.

**Hard rules**

- Caption is **required**; caption + lyrics together must be **≤ 4096 characters** (the GUI shows a live counter).
- Empty lyrics, or lyrics made only of `[Intro]` / `[Guitar Solo]`-style tags with no sung words,
  become `[Instrumental]`: an instrumental with no vocals.
- Lyrics are processed line by line (trimmed, CRLF normalized).
- `keyscale` / `timesignature` etc. are single-line plain text: no newlines, `<think>` or `<|...|>` markers.
- `language` is a lowercase 2–3 letter code (`en`, `zh`, `ko`, ...); the model infers it from lyrics when omitted.
- `bpm` range 0.08–300; `duration` / `max_duration` up to 600 s; with no `duration` the plan picks the
  length (minimum **30 s**).
- **Context vs duration**: music runs at 25 tokens/s, and the prompt, plan (~400–1000 tokens) and, for a cover,
  the ABC score (~1000–2500 tokens) share the context. The cap is **16384**: 4096 ≈ 2.5 min; 8192 ≈ 5 min
  (≈3 min with a cover score); 16384 ≈ 10 min (duration is capped at 600 s). Values between buckets round up
  to 4096/8192/16384 (e.g. 12288 runs as 16384). For a 4–5 minute song (with a score / long lyrics) set
  **LM Context = 16384**. Changing context reloads the LM on
  the next generation; a larger context also grows the KV cache (stored F16: 16384 uses ~0.3 GB more VRAM than 8192).

## Writing the caption

Describe **what the listener hears**; training captions were written that way. Two styles both work:

**A paragraph**:

```text
Classic barroom country: bright lead, shuffling drums and upright-style bass walking on the 2 and 4.
Fiddle answers the vocal lines, steel guitar swells in the turnarounds. Male vocals, tight stacked
harmonies on the hook. Energy builds from toe-tap to full line-dance by the final chorus.
```

**A tag list**:

```text
Retrowave, punch drums, crunch guitars, female expressive vocal, background voices,
brass orchestra, saxophone solo, electric guitar solo, staccato strings
```

What to include, roughly in order of impact:

1. **Genre / style**: the more specific the better (`90s R&B slow jam`, `new jack swing`, `honky tonk`,
   `synthwave`; blends are fine). Artist/band references work as style cues (official examples say
   `Toto-style`, `Steve Perry–style vocal`), but always describe the concrete sound too, since those are
   the words the model was trained to follow.
2. **Vocal**: gender, range, delivery, backing vocals (`tender male tenor with smooth falsetto lifts`,
   `lush four-part male vocal harmonies`, `breathy whispered female vocal`, `gospel choir backing`).
   For instrumentals write `instrumental` and leave the lyrics empty.
3. **Instruments**: the ones carrying the song (`warm Rhodes electric piano, finger snaps, fretless bass,
   saxophone fills`).
4. **Mood and energy arc**: `bittersweet, romantic, nostalgic`; how it builds (`intimate intro, soft verse,
   pre-chorus build, big harmony-filled chorus, stripped-back bridge, soaring final chorus`).
5. **Production**: `silky early-90s analog production`, `wide polished mix`, `lo-fi`, `vinyl crackle`.
6. **Tempo**: `slow 76 BPM groove` in prose is a hint; use the `bpm` parameter to pin it down.

Tips:

- Example captions are about 30–600 characters (median ~350); one or two concrete details are usually enough.
- Avoid contradictions (`slow, high-energy dance track`) — the plan picks one side.
- English captions with lyrics in the song's language are the safest combination.
- Longer captions leave less of the 4096-character budget for lyrics.

## Writing the lyrics

One line per sung phrase, grouped into sections that start with a bracketed tag. **Add a short
arrangement note after a dash** — training lyrics are annotated like this and it is the most direct
way to control each section:

```text
[Intro - Rhodes Piano, Soft Finger Snaps]

[Verse 1 - Tender Male Lead, Warm Rhodes, Sparse Finger Snaps]
Seventeen on the gravel road beneath the county lights
You wore your hair pulled back, a denim jacket, hand in mine

[Pre-Chorus - Soft Bass Enters, Gentle Strings]
And I walked you to the station on that gray October day

[Chorus - Full Band, Lush Four-Part Male Harmonies]
Small town girl, don't let those city lights change you
```

Common tags: `[Intro]`, `[Verse 1]`, `[Verse 2]`, `[Pre-Chorus]`, `[Chorus]`, `[Post-Chorus]`,
`[Bridge]`, `[Breakdown]`, `[Instrumental Break]`, `[Guitar Solo]`, `[Sax Solo]`, `[Interlude]`,
`[Final Chorus]`, `[Outro]`. Rules:

- **A section with no words is an instrumental**: put a tag line alone, e.g.
  `[Guitar Break - Mellow Clean Electric Guitar, Saxophone Fills]`.
- **Number the verses** (`[Verse 1]`, `[Verse 2]`); **write every chorus out in full** — the model only
  sings what is written and will not repeat a chorus written once.
- **Backing vocals / ad-libs go in parentheses**: `(Ooh...)`, `(I'll be waiting here for you)`.
- **Write out vocalizations**: `Ooh`, `Mm-hmm`, `Whoa-oh`, `Na na na`.
- **Singability**: keep lines within a section of similar length; very long lines get rushed.
- **Do not write**: stage directions outside tags, numbering, emoji, or anything that should not be sung.
- **Match the duration**: a 3-minute pop/R&B song typically has 2 verses, a pre-chorus, 2–3 full choruses
  and a bridge (plus intro/outro). Too many words get rushed or cut off; too few leave long instrumental
  stretches. Without `duration`, lyric volume and sections decide the length (minimum 30 s).

## Pin down values with parameters (CLI / GUI)

Prose only guides the plan; these settings are written into the plan directly:

| Item | Generate tab / CLI | Notes |
|---|---|---|
| Description | `--caption` / Caption | required; with lyrics ≤ 4096 chars |
| Lyrics | `--lyrics` / `--lyrics-file` / Lyrics | may be empty (`[Instrumental]`) |
| Duration | `--duration` / uncheck "时长自动" | seconds 0.08–600; music budget = 25 × duration tokens |
| Max duration | `--max-duration` / 最大时长上限 | ceiling for the plan and budget, default 600 |
| Tempo | `--bpm` / 指定 BPM | 0.08–300, written into the plan |
| Key | `--keyscale` / 指定调性 | e.g. `"D major"`, `"Eb major"`, `"F# minor"` |
| Time signature | `--timesignature` / 指定拍号 | beats per bar, e.g. `4`, `3`, `6` |
| Language | `--language` / 演唱语言 | 2–3 letter code, e.g. `en`, `zh`, `ko` |
| Seed | `--seed` / 随机种子 Seed | different seeds are different songs; try seeds before rewriting |
| Write a score | `--abc` / 让模型先写乐谱 | LM writes a full ABC score before music (slower; can get long) |
| Follow a score | `--score FILE` / score box | cover/rewrite: given ABC replaces the model score; its K/M/Q become given key/metre/tempo |
| Transposition | `--score-semitones` / `--score-octaves` / transpose controls | whole score ±12 semitones, vocal ±2 octaves (whole score first, then vocal) |
| Solver | `--sampler` / `--steps` / DiT 求解器 | default `midpoint` 16 intervals (32 forwards); `ab3` 15 intervals (16 forwards) |
| LM sampling | `--sampling JSON` / 分阶段采样 JSON | per-stage `plan`/`abc`/`music`: temperature 0.05–2, top_k 1–1000, top_p 0.01–1, penalty 1–2, window 0–100 |
| Context | `--context` / LM 上下文 Context | default 4096 (≈2.5 min); 8192 for ~5 min plain songs; 16384 for 4–5 min with a score; max 16384 (≈10 min) |

Notes:

- Specify exact `bpm / keyscale / timesignature / language` as parameters rather than prose.
- The model may end a song slightly before the requested duration; the result reports the actual length.
- `--abc` makes the LM write a full score first; on some prompts/durations it writes 2000+ tokens and takes
  1–2 minutes — leave it off for a quick song.
- Default sampling settings are the evaluation recipe; leave them alone unless experimenting (lower music
  temperature is safer/more repetitive, higher is more varied and more error-prone).
- Covers: transcribe with SheetSage2 → "send to Generate as cover score" → describe only the new style,
  vocals and instruments. Tick `melody-only` if you do not want chords.

## Checklist

- [ ] Caption covers genre, vocals, main instruments, mood (and optionally production/tempo), no contradictions.
- [ ] Lyrics are sectioned with bracketed tags and short arrangement notes.
- [ ] Every chorus occurrence is written out in full.
- [ ] Lyric amount matches the requested duration, or `duration` is set (with a matching context size).
- [ ] Exact tempo, key, metre and language are given as parameters, not only in prose.
- [ ] Caption + lyrics ≤ 4096 characters.
- [ ] Try several seeds before rewriting a nearly-good prompt.
