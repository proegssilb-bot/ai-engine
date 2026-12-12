//! llama.cpp's log, captured. llama.cpp logs through one process-global
//! callback; lines are kept in a bounded buffer and optionally echoed.
//!
//! Don't parse placement from these lines: they've been wrong before (D4).
//! Use [`crate::verify`].

use crate::sys;
use std::collections::VecDeque;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

const KEEP: usize = 4096;

static LINES: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
/// Echo lines at this level or above to stderr; 0 echoes nothing.
static ECHO_MIN: AtomicU32 = AtomicU32::new(0);
/// The level of the last line that wasn't a continuation, so continuations
/// (`GGML_LOG_LEVEL_CONT`) are echoed or not along with it.
static LAST_LEVEL: AtomicU32 = AtomicU32::new(sys::ggml_log_level_GGML_LOG_LEVEL_INFO);

/// How important a log line is, as ggml rates it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    fn ggml(self) -> u32 {
        match self {
            Level::Debug => sys::ggml_log_level_GGML_LOG_LEVEL_DEBUG,
            Level::Info => sys::ggml_log_level_GGML_LOG_LEVEL_INFO,
            Level::Warn => sys::ggml_log_level_GGML_LOG_LEVEL_WARN,
            Level::Error => sys::ggml_log_level_GGML_LOG_LEVEL_ERROR,
        }
    }
}
/// llama.cpp sends partial lines; this holds the unfinished one.
static PENDING: Mutex<String> = Mutex::new(String::new());

pub(crate) unsafe fn install() {
    // SAFETY: The callback is an `extern "C"` function with the signature ggml expects and no
    // user data; it stays valid for the whole process.
    unsafe { sys::llama_log_set(Some(callback), std::ptr::null_mut()) };
}

/// ggml's callback types are "C-unwind" (like all of llama.cpp's API here), so
/// a panic must not leave: unwinding into ggml's C frames isn't allowed. Any
/// panic is caught and ends the process instead.
unsafe extern "C-unwind" fn callback(
    level: sys::ggml_log_level,
    text: *const libc::c_char,
    _: *mut c_void,
) {
    if text.is_null() {
        return;
    }
    // SAFETY: ggml passes a NUL-terminated message that is valid for the duration of the
    // callback (non-null, checked); it is copied here, before returning.
    let s = unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned();
    if std::panic::catch_unwind(|| record(level, &s)).is_err() {
        std::process::abort();
    }
}

/// Whether a line at ggml `level` is echoed, given the level of the line
/// before it (for continuations) and the echo threshold (0 = off).
fn echoes(level: u32, last: u32, min: u32) -> bool {
    let level = if level == sys::ggml_log_level_GGML_LOG_LEVEL_CONT {
        last
    } else {
        level
    };
    min != 0 && level >= min
}

fn record(level: u32, s: &str) {
    let last = if level == sys::ggml_log_level_GGML_LOG_LEVEL_CONT {
        LAST_LEVEL.load(Ordering::Relaxed)
    } else {
        LAST_LEVEL.store(level, Ordering::Relaxed);
        level
    };
    if echoes(level, last, ECHO_MIN.load(Ordering::Relaxed)) {
        // Not eprint!: it panics if stderr is closed, and a panic can't cross
        // back into C (it would abort the process).
        let _ = std::io::Write::write_all(&mut std::io::stderr(), s.as_bytes());
    }
    let mut pending = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    pending.push_str(s);
    while let Some(i) = pending.find('\n') {
        let line: String = pending.drain(..=i).collect();
        let mut lines = LINES.lock().unwrap_or_else(PoisonError::into_inner);
        if lines.len() == KEEP {
            lines.pop_front();
        }
        lines.push_back(line.trim_end().to_string());
    }
}

/// Echo llama.cpp's log to stderr as it arrives, every level.
pub fn set_echo(on: bool) {
    ECHO_MIN.store(if on { Level::Debug.ggml() } else { 0 }, Ordering::Relaxed);
}

/// Echo llama.cpp's log lines at `min` or above to stderr as they arrive.
pub fn set_echo_level(min: Level) {
    ECHO_MIN.store(min.ggml(), Ordering::Relaxed);
}

/// The most recent captured lines (up to 4096).
pub fn recent() -> Vec<String> {
    LINES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .cloned()
        .collect()
}

/// Recent lines containing `needle`, newest last.
pub fn grep(needle: &str) -> Vec<String> {
    LINES
        .lock()
        .unwrap()
        .iter()
        .filter(|l| l.contains(needle))
        .cloned()
        .collect()
}

/// Last few lines, for error messages.
pub fn tail(n: usize) -> String {
    let lines = LINES.lock().unwrap_or_else(PoisonError::into_inner);
    let skip = lines.len().saturating_sub(n);
    lines
        .iter()
        .skip(skip)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONT: u32 = sys::ggml_log_level_GGML_LOG_LEVEL_CONT;

    #[test]
    fn echo_threshold_filters_by_level() {
        let info = Level::Info.ggml();
        assert!(!echoes(Level::Debug.ggml(), info, info));
        assert!(echoes(Level::Info.ggml(), info, info));
        assert!(echoes(Level::Error.ggml(), info, info));
        assert!(!echoes(Level::Error.ggml(), info, 0), "0 echoes nothing");
    }

    #[test]
    fn continuations_follow_the_line_they_continue() {
        let info = Level::Info.ggml();
        assert!(echoes(CONT, Level::Warn.ggml(), info));
        assert!(!echoes(CONT, Level::Debug.ggml(), info));
    }
}
