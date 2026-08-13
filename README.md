# chuks_whisper — User Manual

On-device speech-to-text in Chuks. `chuks_whisper` is a self-contained Rust
`cdylib` shim over [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (via
the [`whisper-rs`](https://crates.io/crates/whisper-rs) crate), statically
linked. Transcribe a 16kHz mono WAV to **word-timestamped** text natively, no
Python, no cloud, ideal for video captions, subtitles, and voice features.

---

## Install

```bash
chuks add @chuks/whisper
```

You also need a Whisper GGML model file (not bundled). Download one from
[ggerganov/whisper.cpp on Hugging Face](https://huggingface.co/ggerganov/whisper.cpp),
for example `ggml-base.en.bin` (~148MB, English) or `ggml-tiny.en.bin` (~78MB,
faster).

---

## Quick start

```chuks
import { Whisper, WhisperModel, Segment, TranscribeOptions } from "pkg/@chuks/whisper"

const whisper = new Whisper()                          // builds/loads the cached shim
const model = whisper.model("./ggml-base.en.bin")      // load once, reuse

// Audio must be a 16kHz mono WAV. Produce one with ffmpeg:
//   ffmpeg -i input.mp4 -ar 16000 -ac 1 -c:a pcm_s16le speech.wav
const words: []Segment = model.transcribe("./speech.wav")

var i = 0
while (i < words.length) {
    const w = words[i]
    println(string(w.t0) + "ms -> " + string(w.t1) + "ms  " + w.text)
    i = i + 1
}

model.close()
```

Output (word-level timing, in milliseconds):

```
850ms -> 1590ms  fellow
1590ms -> 2850ms  Americans
```

---

## API

### `new Whisper(shimDir?)`

Builds (or loads the cached) shim. `shimDir` defaults to
`chuks_packages/@chuks/whisper`; pass an explicit **absolute** path when the
process runs from an unpredictable working directory (for example an app engine
spawned by a host process).

### `whisper.model(path, useGpu?) -> WhisperModel`

Load a GGML model. `useGpu` (default `true`) uses a GPU backend when one is
compiled and available, and falls back to CPU otherwise. Reuse the model across
many `transcribe()` calls.

**GPU backends.** Metal is enabled by default on macOS (a system framework).
CUDA and Vulkan are opt-in cargo features on the shim (`--features cuda` /
`--features vulkan`, built where the SDK is present). CPU alone is already
~20-35x realtime, so GPU is a bonus, not a requirement.

### `model.transcribe(wavPath, opts?) -> []Segment`

Transcribe a **16kHz mono WAV** to segments. Throws on failure (read
`whisper.lastError()` for details).

`TranscribeOptions`:

| Field            | Default | Description                                                                 |
| ---------------- | ------- | --------------------------------------------------------------------------- |
| `lang`           | `""`    | `""` = auto-detect, `"en"` = English, etc.                                  |
| `threads`        | `0`     | CPU threads (`0` = default, 4).                                             |
| `wordTimestamps` | `true`  | One `Segment` per word (karaoke-style timings).                            |
| `translate`      | `false` | Translate the speech to English.                                           |
| `vadModelPath`   | `""`    | `""` = off; a Silero VAD ggml path enables VAD (whisper skips silence).     |

With `wordTimestamps = false`, each `Segment` is a phrase/sentence instead of a
single word.

### `model.transcribeSamples(samples, opts?) -> []Segment`

Transcribe raw **16kHz mono** samples (a `[]float` in `[-1, 1]`) directly,
skipping the WAV round-trip, for callers that already have audio in memory.

```chuks
const cues = model.transcribeSamples(samples, opts)
```

### VAD (skip silence)

Point `vadModelPath` at a Silero VAD ggml model (download
`ggml-silero-v5.1.2.bin` from
[ggml-org/whisper-vad](https://huggingface.co/ggml-org/whisper-vad)). Whisper
then skips non-speech regions, faster and cleaner on long recordings with gaps.

```chuks
const opts = new TranscribeOptions()
opts.vadModelPath = "./ggml-silero-v5.1.2.bin"
const cues = model.transcribe("./speech.wav", opts)
```

`Segment`:

| Field  | Type     | Description               |
| ------ | -------- | ------------------------- |
| `t0`   | `int`    | Start time, milliseconds. |
| `t1`   | `int`    | End time, milliseconds.   |
| `text` | `string` | The transcribed text.     |

```chuks
const opts = new TranscribeOptions()
opts.wordTimestamps = false      // phrase-level cues
opts.lang = "en"
const cues = model.transcribe("./speech.wav", opts)
```

---

## Audio format

whisper.cpp expects **16kHz, mono, PCM WAV** (16-bit int or 32-bit float). The
shim reads the WAV and downmixes to mono if needed, but it does **not** resample,
so pass 16kHz. Extract from any media with ffmpeg:

```bash
ffmpeg -i input.mp4 -ar 16000 -ac 1 -c:a pcm_s16le speech.wav
```

## Memory

`WhisperModel` owns Rust-side state; call `.close()` when done. Transcription is
not thread-safe on a single model, serialize calls (one at a time) or load a
model per worker.

## See also

- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) — the inference engine.
- [Whisper GGML models](https://huggingface.co/ggerganov/whisper.cpp) — model files.
- [@chuks/onnx](https://github.com/chuks-lang/chuks_onnx) — general ONNX inference.
