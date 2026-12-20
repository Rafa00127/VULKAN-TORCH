# ACE Music V1 Flash generation · SheetSage2 transcription · PyQt6 GUI (Python port)

**🌏 Language / 语言:** [中文](acemusic.md) · **English**

Three capabilities, all on the **Python side** of [vulkan-torch](../README.md) (`example/python/`):

- **ACE Music V1 Flash generation** ([`acemusic_vt/`](../example/python/acemusic_vt/)): text/lyrics → a whole
  48 kHz stereo song (looped Qwen3.5-2B LM + 2B flow-matching DiT + spectral decoder), with **ABC transposition /
  vocal octave shift**.
- **SheetSage2 transcription** ([`sheetsage2_vt/`](../example/python/sheetsage2_vt/)): music audio → ABC score /
  MIDI / timed annotations (MERT-v2-FullSong encoder + BART decoder + grammar-constrained greedy decoding, all on
  vulkantorch).
- **Integrated PyQt6 GUI** (`python -m acemusic_vt.gui`): generation + transcription + transposition + weight
  lifecycle management.

Models are standard **GGUF** files under the repo's `model/`:

```
model/acemusic/
  lm.f16.gguf  dit.f16.gguf  decoder.f32.gguf
  lm.config.json  loop.json  lm.tokenizer.json  dit.config.json  dit.tokenizer.json  decoder.config.json
model/sheetsage2/
  sheetsage2.f32.gguf         (MERT-v2-FullSong + SheetSage2 attention LoRA merged in + BART decoder)
  sheetsage2.config.json
```

Convert once from the released checkpoints:

```bat
python tools\convert\convert_acemusic_to_gguf.py
python tools\convert\convert_sheetsage2_to_gguf.py
```

- ACE source: the unquantised weights (`lm/`, `dit/`, `decoder/`, `config.json`) from Hugging Face
  `ACE-Music/ACE-Music-V1-Flash`:
  ```bat
  hf download ACE-Music/ACE-Music-V1-Flash --include "lm/*" --include "dit/*" --include "decoder/*" --include "config.json" --local-dir 移植参考\ACE-Music-V1-Flash\models
  ```
  Matrices F16 (bf16→f16 LUT, bit-identical), norms/biases/conv kernels F32; `ACEMUSIC_MODEL_DIR` overrides the dir
  (the source dir can be set with `--source` / `ACEMUSIC_HF_DIR`).
- SheetSage2 source: `移植参考/sheetsage2/{SheetSage2,MERT-v2-FullSong}`:
  ```bat
  hf download m-a-p/SheetSage2 --local-dir 移植参考\sheetsage2\SheetSage2 --exclude "render_assets/*"
  hf download m-a-p/MERT-v2-FullSong --local-dir 移植参考\sheetsage2\MERT-v2-FullSong
  ```
  The converter merges the attention LoRA adapters into the MERT projections in float32 (`W += 2·B@A`); all tensors
  are stored F32. `SHEETSAGE2_MODEL_DIR` / `SHEETSAGE2_GGUF` override the paths.
- Python packages: `pip install -r example\python\acemusic_vt\requirements.txt` and
  `pip install -r example\python\sheetsage2_vt\requirements.txt` (numpy, scipy, soundfile, tokenizers, py3langid,
  gguf, mir_eval, pretty_midi; PyQt6 for the GUI; FFmpeg on PATH to decode non-WAV audio).
- License: **SheetSage2 and MERT-v2-FullSong weights are CC BY-NC 4.0 (non-commercial only)**.

---

## 1. Song generation (CLI)

> Caption/lyrics writing rules, limits and parameter guidance: see **[acemusic-prompting.en.md](acemusic-prompting.en.md)**.

```bat
python -m acemusic_vt.cli ^
  --caption "A cheerful pop song about summer" ^
  --lyrics "[Verse]\nHello world, we sing today" ^
  --duration 30 --seed 42 -o runs\song.wav
```

Lyrics can also come from `--lyrics-file lyrics.txt`. Without `--duration` the model's plan picks the length
(capped at 600 s). Output: 24-bit / 48 kHz stereo WAV, −16 LUFS gain + 4× oversampled soft clip (same as the
official export).

| Option | Default | Meaning |
|---|---|---|
| `--caption` | required | style/content description (≤ 4096 chars with lyrics) |
| `--lyrics` / `--lyrics-file` | empty | lyrics (`[Instrumental]` for instrumental) |
| `--duration` | model decides | seconds (<= 600); also the LM music-token budget (25 tokens/s) |
| `--max-duration` | 600 | ceiling for the plan duration and budget |
| `--bpm` | model decides | written into the plan (0.08-300) |
| `--keyscale` | model decides | written into the plan, e.g. `"D major"` / `"F# minor"` |
| `--timesignature` | model decides | written into the plan, e.g. `4`, `3` |
| `--language` | model decides | vocal language code, e.g. `en`, `zh` |
| `--seed` | 42 | sampler seed and DiT noise seed |
| `--abc` | off | write an ABC score (melody/chords) before the music tokens |
| `--score FILE` | — | follow a given ABC score (cover): plan first, then this score replaces the model-written one; its K/M/Q become given key/metre/tempo |
| `--score-semitones N` | 0 | transpose the whole score by semitones (−12..12): key, all voices and chords, re-spelled in the new key |
| `--score-octaves N` | 0 | move the vocal voice by octaves (−2..2): vocal only (`V: Vocal/voice` or first melody), key/accompaniment unchanged |
| `--plan-caption TEXT` | empty (no override) | replace the caption inside the plan (≤2048 chars): duration/bpm/key/language still come from the model or flags, but the description text is locked and drives the score, music tokens and DiT condition |
| `--plan-caption-prompt` | off | also use `--plan-caption` as the main caption in the score/music-token prompts (official `plan_caption_prompt`; needs `--plan-caption`) |
| `--sampler` | `midpoint` | DiT flow solver: `midpoint` (official default) / `ab3` / `euler` / `euler16` / `euler50` |
| `--steps` | by solver | solver intervals: midpoint 16 -> 32 forwards, ab3 15 -> 16 forwards, euler 16 |
| `--sampling JSON` | official defaults | per-stage LM sampling overrides, e.g. `'{"music": {"temperature": 0.9, "top_k": 50}}'` (ranges: temperature 0.05-2, top_k 1-1000, top_p 0.01-1, penalty 1-2, window 0-100) |
| `--context` | 4096 | LM context in tokens (max 16384; values between buckets round up to 4096/8192/16384): 4096 ≈ 2.5 min; 8192 ≈ 5 min (≈3 min with a cover score); 16384 ≈ 10 min. Music runs at 25 tokens/s and prompt/plan/score share the context |
| `--streaming` | off | render audio in official streaming windows (first 768 frames = 30.72 s, then 256-frame lookback + 512 new frames = 20.48 s; CLI has no live playback; final WAV uses the same -16 LUFS master) |
| `-o` / `--out` | `runs/song.wav` | output WAV |
| `--quiet` | off | no progress logs |

Transposition order matches the official UI: `--score-semitones` (whole score) then `--score-octaves` (vocal).
It applies to a given `--score`, or (without `--score`) to the score the model writes with `--abc`; the moved score
is what conditions generation and is returned. The official 200-prompt gallery lives in the clone at
`acemusic/data/examples.json`.
Note: `--abc` makes the LM write a full score before the music tokens; on some prompts/durations the model writes a
very long score (2000+ tokens, 1–2 minutes to finish). That is model behaviour; leave `--abc` off for a quick song.

---

## 2. Transcription (SheetSage2, CLI)

```bat
python -m sheetsage2_vt.cli song.wav --output out\score
```

Any audio (wav/mp3/flac/m4a…; FFmpeg decodes to mono 24 kHz without amplitude normalization) → 300 s sliding
windows (long songs overlap-stitched) → ABC / MIDI / annotations. Output directory (same as the official export):

```
score.abc               editable lead sheet with chords (chords omitted with melody_only)
transcription.mid       melodies + chord accompaniment; melody_vocal.mid / melody_instrumental.mid / chords.mid
events.json / events.tsv / *.lab / playback.json
tokens.txt / tokens.json
tensors/window-XXXX/    optional exports (audio.npz, tokens.npz, index.json)
result.json
```

| Option | Default | Meaning |
|---|---|---|
| `audio` | required | input audio file |
| `--output` / `-o` | `output` | output directory |
| `--model` | `model\sheetsage2\sheetsage2.f32.gguf` | GGUF weights |
| `--preset` | `default` | window preset: `default` (overlap 200 s / lookahead 100 s), `paper` (overlap 100 s / lookahead 0 s, fixed) |
| `--max-seconds` | — | only transcribe the first N seconds |
| `--overlap` / `--lookahead` | by preset | override window overlap / right-hand lookahead (seconds; require 0 ≤ lookahead ≤ overlap < 300; fixed under paper) |
| `--prompts NAME...` | all six | task prompts: `timestamp` (required), `downbeat_meter`, `structure`, `key`, `chord_majmin`/`chord_full`, `melody_vocal`/`melody_full` (same-group prompts are mutually exclusive) |
| `--melody-only` | off | keep both melodies, omit chords from ABC and playback (raw annotations unchanged) |
| `--export-logits` | off | save per-step vocabulary logits (`logits` in `tensors/window-XXXX/tokens.npz`) |
| `--export-scores` | off | save per-step grammar-masked scores (`scores`) |
| `--export-embeddings` | off | save encoder memory `encoder_last_hidden_state`, frame mask, frame times and input hidden state (`audio.npz`) |
| `--all-layers` | off | also save all 24 MERT block outputs (`backbone_hidden_states.*` in `audio.npz`) |
| `--quiet` / `-q` | off | no progress logs |

Notes:

- Tensor exports are NumPy `.npz/.npy` (the official tool writes safetensors). `--render-audio` / `--render-score`
  (piano preview, PDF/SVG score) are **not ported** (the official `render_assets` were not downloaded).
- `--dtype`, `--device`, `--revision`, `--local-files-only` are accepted for CLI compatibility only; weights run at
  the precision stored in the GGUF.
- Single-window (≤ 300 s) audio matches the official float32 reference token-for-token (10 s/153 tokens, 30 s/294
  tokens tested) and the ABC/MIDI/annotation files are byte-identical to the official output. On > 300 s multi-window
  input, the Vulkan fp32 matrix-core floor (~1e-3) can flip a time token by 0.08 s late in a long window and drift
  afterwards; results stay musically consistent.

---

## 3. PyQt6 GUI (ACE Music Studio)

**Double-click to open**: double-click `example/python/acemusic_vt/gui.py`, or the desktop shortcut
`ACE Music Studio.lnk` (launches the same file with `pythonw`, no console; startup failures pop up
a dialog and are logged to `data/acemusic/gui_error.log`). From a terminal, the equivalent is:

```bat
python -m acemusic_vt.gui
```

Four tabs:

- **Generate**: every generation parameter (caption, **Plan Caption override** (optional; locks the description
  the plan may rewrite, with 「复制主 Caption」/「清空」 buttons and a 「同步替换后续提示词」 checkbox), lyrics/file,
  duration/auto, max-duration, bpm, key (drop-down: 12 roots x major/minor, or type a custom key), timesignature, language, seed, abc, score file/editor, semitone +
  vocal-octave transposition with preview, sampler, steps, context, per-stage sampling JSON, output WAV) with
  live log and plan/score preview on the right.
  - **The mouse wheel never edits values**: seed, duration, bpm, semitone/octave, steps, context and every other spin box, combo box and slider ignore the wheel -- scrolling with the cursor over them only scrolls the form. Values are still editable by typing, the arrow keys or the drop-down list.
  - **Streaming output (listen while generating)** is on by default when QtMultimedia is available. As soon as the
    LM has written the first 768 frames (30.72 s) of music tokens, the first window is rendered and playback starts;
    each later window looks back 256 frames (10.24 s) and adds 512 new frames (20.48 s). A preview-volume slider
    only affects monitoring (the final WAV is still mastered to -16 LUFS as usual). Uncheck for whole-song
    rendering (one DiT pass + one decode after the LM finishes). Streaming keeps LM + DiT + decoder resident
    (~10 GiB weights plus small window graphs); uncheck it if VRAM is tight.
  - **Playback progress bar**: below the generation progress bar there is a playback row — `▶ 播放结果 /
    暂停 / ▶ 继续` (play result / pause / resume), `■` stop, a progress slider and the clock (e.g.
    `1:12.4 / 3:28.0`). While streaming it follows the live preview (slider read-only, total = target length);
    after generation, `▶ 播放结果` replays the saved WAV through the same sink and volume slider, and the slider
    can be dragged to seek. The position is the audio actually played by the device, independent of the
    generation progress bar.
- **Transcribe (SheetSage2)**: audio/output dir, preset, max-seconds, overlap/lookahead, prompt checkboxes
  (timestamp/downbeat_meter/structure/key/chord task/melody task), melody-only, export options; log and editable ABC
  on the right, with Save ABC and **“send to Generate as cover score”**.
- **Models**: device and loaded-weight status, per-model load/unload, load all music weights, unload all, plus:
  - **Resident weights**: keep weights on the device between jobs so repeated generations skip reloading; can be
    auto-loaded at startup.
  - **Auto-unload music weights before transcribing**: if LM/DiT/decoder are loaded when a transcription starts, they
    are unloaded first to free VRAM for SheetSage2; the next generation reloads them on demand (also in resident
    mode).
- **Settings**: the four GGUF paths, default sampler/steps/context/output dir, license/notes (SheetSage2/MERT
  weights CC BY-NC 4.0).

Form values and flags persist via QSettings. All model work runs sequentially on one background thread that owns
the vulkantorch `Runtime` and `ModelManager`, so the UI never blocks.

---

## 4. Pipeline (same as the official reference)

**Generation**: LM stages (plan ≤1024 tokens → optional ABC ≤8192 → music tokens at 25/s, 32 768-token vocab) →
DiT (two causal Qwen3.5 text towers at 1024-dim → 24-layer bidirectional backbone with odd GDN reverse scans and
18–23 refiner layers → flow ODE, midpoint 16 steps = 32 forwards / ab3 15 steps = 16 forwards → 128-channel latent
at 25 fps) → decoder (bottleneck + 7 upsampling blocks + centered iSTFT, chunks of 128 frames with overlap 32).

**Streaming output (same as the official tool)**: first window = 768 frames (30.72 s); later windows look back
256 frames (10.24 s), lock 240 of them and re-denoise only 16 (`redo=16`), then add 512 new frames (20.48 s).
Every window uses the song seed's noise and the previous window latent as `reference`; only the stable prefix
(non-final `end − 256 frames`) is published, and the 256-frame pending tail cross-fades linearly into the next
window's opening so the seams are inaudible. The LM runs ~96 tokens/s while playback consumes 25 tokens/s, so
LM and window rendering stay ahead of playback.

**Transcription**: mel frontend (2048 FFT / hop 240 / 128 mels, exact torchaudio reproduction on CPU) → 3 ConvNext
blocks (128/512/1024, stride 1/2/2, GRN) → 24 Conformer layers (1024-dim, 16×64, NEOX RoPE, depthwise conv k31) →
`layer_weight` softmax mix + projection (512) → sliding windows with overlap prefixes → BART 6-layer decoder with
prompt-grammar greedy decoding (31 678-token vocabulary: time/beat/structure/key/chord/pitch/duration) → stitched
events + time map → key-aware chord spelling and ABC/MIDI/LAB export.

---

## 5. Scope & validation

- **Generation**: whole-song mode and **official-style streaming windows** (on by default in the GUI, `--streaming`
  in the CLI). Not ported from the official app: retake (fork/rewrite from a frame), LoRA, the DSpark drafter, the
  concurrency queue, the official HTTP/desktop service (this repo has the CLI + this GUI).
  Sampling uses numpy PCG64 with the reference recipe/distribution, so the same `--seed` does not reproduce the
  official token stream bit-for-bit (LM logits match the official float32 baseline to rel ~3e-5 prefill / ~1e-4 per
  step); a seed also no longer reproduces builds from before `7a17931`.
- **Repeat recovery**: if the music stage writes one token id over and over (16 times with penalty sampling, 250
  times without), it rewinds to before that run and continues with a different seed (official `RepeatGuard`, at
  most 3 times per song, with a warning in the log).
- **Streaming VRAM**: streaming keeps LM + DiT + decoder resident at once (~10 GiB weights). Measured on RX 7900 XTX
  (including ~3.5 GiB desktop baseline) the adapter dedicated-usage peak is **~18 GiB** (35 s long-lyrics streaming
  test, LM context 8192). A larger context grows the KV cache linearly (KV is stored F16: 16384 uses ~0.3 GB more
  than 8192) — fits a 24 GB card; uncheck streaming or lower the context if VRAM is tight.
- **Streaming latency**: a 768-frame DiT window takes ~2.5–2.8 s (short prompt) / ~4.4 s (long lyrics) plus ~1.9 s
  decode, overlapped with the remaining LM tokens. The LM prefix prefill runs in batched causal chunks (128 tokens,
  then 32/8-token tail chunks, single-token steps under 8): a 1000-token prefix takes ~0.34 s (was ~10 s token by
  token). 35 s long-lyrics test: first window ~23 s, total ~28.5 s; 40 s short prompt: first sound ~21 s, total
  ~26 s; 10 s single window: ~16 s.
- Generation error vs the official float32 reference: LM logits rel 3e-5 (prefill) to ~1e-4 (per step), DiT velocity
  ~1e-3, text towers ~7e-4, decoder PCM ~1e-3 (the official BF16 reference carries ~1% quantization noise of its own).
- **SheetSage2**: mel 1e-8, subsampling 4e-4, encoder memory 6e-3, decoder logits 3e-4; single-window outputs are
  byte-identical to the official tool (above); multi-window differences are described in section 2. Rendering
  (`render_audio`/`render_score`) is not ported.
- Weights are GGUF: ACE stores F16 matrices + F32 accumulation; SheetSage2 stores everything F32. One `vt.Memory`
  stays under 1.7 GB (the Vulkan driver's 2 GiB single-buffer cap).
- Approximate VRAM (weights only): LM 3.8 GB + DiT 5.5 GB + decoder 0.7 GB + SheetSage2 2.5 GB; non-resident mode
  loads and frees stage by stage.

## Rough timings (RX 7900 XTX)

| Task | Time |
|---|---|
| Generate 10 s / 30 s / 156 s | ~18 s / ~32 s / ~88 s (non-resident, including stage loads) |
| SheetSage2 load + 10 s transcription (CLI) | 1.5–2.3 s load + ~1.5 s inference, ~3.7 s total (official CPU reference ~18 s) |
| SheetSage2 on a 312 s clip (2 windows) | ~11.6 s |
| Generate 10 s (streaming, single final window) | ~16 s (LM stages 6 s + DiT/decoder loads 4.8 s + the single window render/decode, overlapped with the LM tail) |
| Generate 40 s (streaming, 2 windows, short prompt) | first audio at ~21 s, total ~26 s (window 1: 768-frame DiT 2.8 s + decode 1.9 s) |
| Generate 35 s (streaming, 2 windows, long lyrics) | first window at ~23 s (window 1: DiT 4.4 s + decode 1.9 s), total ~28.5 s (LM stages 21 s incl. window renders) |
| Repeated GUI generation in resident mode | skips per-stage weight loads (LM 2.9 s, DiT 3.6 s, decoder 0.4 s); streaming also needs DiT/decoder resident with LM |
