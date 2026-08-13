// chuks_whisper_shim — C-ABI bridge over whisper.cpp (the `whisper-rs` crate, 0.16).
//
// Foundation for `@chuks/whisper`: load a Whisper GGML model and transcribe a
// 16kHz mono WAV to word-timestamped JSON, natively, no cloud. Handle-based:
//   *mut ContextH  — a loaded model (freed by whisper_free)
// Strings returned to Chuks are freed via whisper_free_string.
//
// All whisper-rs API used here is verified against whisper-rs-0.16.0 source.

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::slice;

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

thread_local! {
    static LAST_ERR: RefCell<String> = RefCell::new(String::new());
}
fn set_err(s: impl Into<String>) {
    LAST_ERR.with(|e| *e.borrow_mut() = s.into());
}
unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        CStr::from_ptr(p).to_str().ok()
    }
}
fn ret_cstr(s: String) -> *mut c_char {
    CString::new(s).map(|c| c.into_raw()).unwrap_or(ptr::null_mut())
}

// A loaded model. One context can spawn many transcription states.
pub struct ContextH {
    ctx: WhisperContext,
}

// ── Load / free ─────────────────────────────────────────────────────
#[no_mangle]
pub extern "C" fn whisper_new(model_path: *const c_char, use_gpu: c_int) -> *mut ContextH {
    let path = match unsafe { cstr(model_path) } {
        Some(p) => p,
        None => {
            set_err("model_path is null or not UTF-8");
            return ptr::null_mut();
        }
    };
    let mut params = WhisperContextParameters::new();
    params.use_gpu(use_gpu != 0);
    match WhisperContext::new_with_params(path, params) {
        Ok(ctx) => Box::into_raw(Box::new(ContextH { ctx })),
        Err(e) => {
            set_err(format!("load model: {e}"));
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn whisper_free(ctx: *mut ContextH) {
    if !ctx.is_null() {
        // whisper.cpp's context teardown (whisper_free) faults when unwinding
        // its ggml backends in this embedding (dlopen'd shim), even for a fresh
        // load with no transcription. Transcription itself is unaffected, and a
        // process that never frees exits cleanly. A Whisper model is meant to be
        // loaded once and reused for the process lifetime, so we intentionally
        // leak the context (the OS reclaims it at exit) instead of calling the
        // crashing native teardown. Revisit if a newer whisper.cpp fixes it.
        unsafe { std::mem::forget(Box::from_raw(ctx)) };
    }
}

// Read a 16kHz WAV (int or float PCM) into f32 samples in [-1, 1], downmixed to
// mono. The engine's ffmpeg step already produces 16kHz mono; the downmix is a
// safety net.
fn read_wav_f32(path: &str) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("open wav: {e}"))?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()
            .map_err(|e| format!("read wav: {e}"))?,
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max).map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("read wav: {e}"))?
        }
    };
    if spec.channels > 1 {
        let ch = spec.channels as usize;
        Ok(samples
            .chunks(ch)
            .map(|c| c.iter().sum::<f32>() / ch as f32)
            .collect())
    } else {
        Ok(samples)
    }
}

// ── Transcribe ──────────────────────────────────────────────────────
// Shared core: run whisper on f32 samples (16kHz mono), return a JSON array of
// segments [{ "t0": ms, "t1": ms, "text": "..." }]. With word_timestamps each
// segment is a single word (max_len 1 + split on word). A non-empty
// vad_model_path enables VAD, whisper skips non-speech using the given Silero
// VAD model, so long silences are not transcribed.
fn run_full(
    ctx: &mut ContextH,
    audio: Vec<f32>,
    lang: Option<&str>,
    n_threads: c_int,
    word_timestamps: bool,
    translate: bool,
    vad_model_path: Option<&str>,
) -> Result<String, String> {
    let mut state = ctx
        .ctx
        .create_state()
        .map_err(|e| format!("create state: {e}"))?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_n_threads(if n_threads > 0 { n_threads } else { 4 });
    params.set_translate(translate);
    params.set_language(lang);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    if word_timestamps {
        params.set_token_timestamps(true);
        params.set_max_len(1);
        params.set_split_on_word(true);
    }
    // VAD: set the model path first (enable_vad panics otherwise).
    if let Some(p) = vad_model_path {
        if !p.is_empty() {
            params.set_vad_model_path(Some(p));
            params.enable_vad(true);
        }
    }

    state
        .full(params, &audio)
        .map_err(|e| format!("transcribe: {e}"))?;

    let n = state.full_n_segments();
    let mut segs: Vec<serde_json::Value> = Vec::with_capacity(n as usize);
    for i in 0..n {
        if let Some(seg) = state.get_segment(i) {
            // whisper timestamps are centiseconds (1/100s) -> milliseconds.
            let t0 = seg.start_timestamp() * 10;
            let t1 = seg.end_timestamp() * 10;
            let text = seg
                .to_str_lossy()
                .map(|c| c.into_owned())
                .unwrap_or_default();
            segs.push(serde_json::json!({ "t0": t0, "t1": t1, "text": text.trim() }));
        }
    }
    Ok(serde_json::Value::Array(segs).to_string())
}

// Transcribe a 16kHz mono WAV file. `vad_model_path` null/"" = VAD off.
#[no_mangle]
pub extern "C" fn whisper_transcribe(
    ctx: *mut ContextH,
    wav_path: *const c_char,
    lang: *const c_char,    // null/"" = auto-detect
    n_threads: c_int,       // <=0 = default (4)
    word_timestamps: c_int, // 1 = one word per segment
    translate: c_int,       // 1 = translate to English
    vad_model_path: *const c_char,
) -> *mut c_char {
    let ctx = match unsafe { ctx.as_mut() } {
        Some(c) => c,
        None => { set_err("null context"); return ptr::null_mut(); }
    };
    let wav = match unsafe { cstr(wav_path) } {
        Some(p) => p,
        None => { set_err("wav_path is null or not UTF-8"); return ptr::null_mut(); }
    };
    let audio = match read_wav_f32(wav) {
        Ok(a) => a,
        Err(e) => { set_err(e); return ptr::null_mut(); }
    };
    let lang = unsafe { cstr(lang) }.filter(|s| !s.is_empty());
    let vad = unsafe { cstr(vad_model_path) };
    match run_full(ctx, audio, lang, n_threads, word_timestamps != 0, translate != 0, vad) {
        Ok(json) => ret_cstr(json),
        Err(e) => { set_err(e); ptr::null_mut() }
    }
}

// Transcribe raw 16kHz mono samples given as f64 (converted to f32), skipping
// the WAV round-trip. For callers that already have audio in memory.
#[no_mangle]
pub extern "C" fn whisper_transcribe_pcm(
    ctx: *mut ContextH,
    samples: *const f64,
    n_samples: i64,
    lang: *const c_char,
    n_threads: c_int,
    word_timestamps: c_int,
    translate: c_int,
    vad_model_path: *const c_char,
) -> *mut c_char {
    let ctx = match unsafe { ctx.as_mut() } {
        Some(c) => c,
        None => { set_err("null context"); return ptr::null_mut(); }
    };
    if samples.is_null() || n_samples <= 0 {
        set_err("no samples");
        return ptr::null_mut();
    }
    let src = unsafe { slice::from_raw_parts(samples, n_samples as usize) };
    let audio: Vec<f32> = src.iter().map(|&v| v as f32).collect();
    let lang = unsafe { cstr(lang) }.filter(|s| !s.is_empty());
    let vad = unsafe { cstr(vad_model_path) };
    match run_full(ctx, audio, lang, n_threads, word_timestamps != 0, translate != 0, vad) {
        Ok(json) => ret_cstr(json),
        Err(e) => { set_err(e); ptr::null_mut() }
    }
}

// ── Errors / string free ────────────────────────────────────────────
#[no_mangle]
pub extern "C" fn whisper_last_error() -> *mut c_char {
    ret_cstr(LAST_ERR.with(|e| e.borrow().clone()))
}

#[no_mangle]
pub extern "C" fn whisper_free_string(p: *mut c_char) {
    if !p.is_null() {
        unsafe { drop(CString::from_raw(p)) };
    }
}
