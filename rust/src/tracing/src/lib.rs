// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared tracing subscriber and log formatting for vLLM Rust binaries.

mod non_blocking;
pub mod timing;

pub use non_blocking::TracingGuard;

use std::sync::{Mutex, OnceLock, Weak};
use std::{env, fmt, process};

use time::UtcOffset;
use time::macros::format_description;
use tracing::level_filters::LevelFilter;
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::fmt::format::{FormatEvent, FormatFields, Writer};
use tracing_subscriber::fmt::time::FormatTime;
use tracing_subscriber::fmt::{FmtContext, FormattedFields};
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt as _;
use tracing_subscriber::{Layer, Registry};

const CYAN: &str = "\x1b[0;36m";
const GREY: &str = "\x1b[90m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const WHITE: &str = "\x1b[37m";
const RESET: &str = "\x1b[0m";
const VLLM_TIME_FORMAT: &[time::format_description::FormatItem<'static>] =
    format_description!("[month]-[day] [hour]:[minute]:[second]");

#[derive(Default)]
struct TracingInitState {
    initialized: bool,
    guard: Weak<non_blocking::TracingGuardInner>,
}

static TRACING_INIT: OnceLock<Mutex<TracingInitState>> = OnceLock::new();

fn init_tracing_once(
    process_label: &str,
    install: impl FnOnce(non_blocking::NonBlockingWriter),
) -> TracingGuard {
    let mut state = TRACING_INIT
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.initialized {
        return TracingGuard::from_weak(&state.guard);
    }
    let (writer, guard) = non_blocking::stderr(process_label);
    install(writer);
    state.initialized = true;
    state.guard = guard.downgrade();
    guard
}

/// Install the process-wide vLLM-style tracing subscriber.
pub fn init_tracing(process_label: &str) -> TracingGuard {
    init_tracing_once(process_label, |writer| {
        let _ = tracing_subscriber::registry()
            .with(vllm_fmt_layer(process_label, writer))
            .try_init();
    })
}

/// Install the process-wide vLLM-style tracing subscriber, with an
/// additional layer (e.g. the multimodal preprocessing timing collector).
pub fn init_tracing_with<L>(process_label: &str, layer: L) -> TracingGuard
where
    L: Layer<Registry> + Send + Sync + 'static,
{
    init_tracing_once(process_label, |writer| {
        let _ = tracing_subscriber::registry()
            .with(layer)
            .with(vllm_fmt_layer(process_label, writer))
            .try_init();
    })
}

/// The vLLM-style fmt layer filtered by `VLLM_LOGGING_LEVEL` / `RUST_LOG`.
fn vllm_fmt_layer<S>(
    process_label: &str,
    writer: non_blocking::NonBlockingWriter,
) -> impl Layer<S> + Send + Sync + 'static + use<S>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    let filter = build_targets_filter(
        env::var("VLLM_LOGGING_LEVEL").ok().as_deref(),
        env::var("RUST_LOG").ok().as_deref(),
    );
    let formatter = VllmEventFormatter::new(process_label);

    tracing_subscriber::fmt::layer()
        .event_format(formatter)
        .with_writer(writer)
        .with_filter(filter)
}

/// Build the CLI log filter by merging the vLLM-style default level with
/// Rust-style target overrides.
///
/// Precedence:
/// - Start from `VLLM_LOGGING_LEVEL` as the default level for all targets.
/// - If `RUST_LOG` contains a global default level such as `warn`, it overrides
///   `VLLM_LOGGING_LEVEL`.
/// - Any explicit target directives in `RUST_LOG`, such as `hyper=info`, override whichever default
///   level is active for those targets only.
fn build_targets_filter(vllm_logging_level: Option<&str>, rust_log: Option<&str>) -> Targets {
    let mut filter =
        Targets::new().with_default(map_python_log_level(vllm_logging_level.unwrap_or("INFO")));

    if let Some(rust_log) = rust_log
        && !rust_log.is_empty()
    {
        let rust_log_targets: Targets = rust_log.parse().expect("failed to parse `RUST_LOG`");
        if let Some(default_level) = rust_log_targets.default_level() {
            filter = filter.with_default(default_level);
        }
        filter = filter.with_targets(rust_log_targets);
    }

    filter
}

#[derive(Debug, Clone, Copy)]
struct VllmLocalTimer {
    local_offset: UtcOffset,
}

impl Default for VllmLocalTimer {
    fn default() -> Self {
        let local_offset = UtcOffset::current_local_offset().unwrap_or(UtcOffset::UTC);
        Self { local_offset }
    }
}

impl FormatTime for VllmLocalTimer {
    fn format_time(&self, w: &mut Writer<'_>) -> fmt::Result {
        let now = time::OffsetDateTime::now_utc().to_offset(self.local_offset);
        let formatted = now.format(VLLM_TIME_FORMAT).map_err(|_| fmt::Error)?;
        w.write_str(&formatted)
    }
}

#[derive(Debug, Clone)]
struct VllmEventFormatter {
    prefix: String,
    timer: VllmLocalTimer,
}

impl VllmEventFormatter {
    fn new(process_label: &str) -> Self {
        Self {
            prefix: format!("({process_label} pid={})", process::id()),
            timer: VllmLocalTimer::default(),
        }
    }

    fn write_process_prefix(&self, writer: &mut Writer<'_>, ansi: bool) -> fmt::Result {
        write_colored(writer, ansi, Some(CYAN), &self.prefix)?;
        writer.write_char(' ')
    }

    fn write_level(&self, writer: &mut Writer<'_>, level: &Level, ansi: bool) -> fmt::Result {
        let (text, color) = match *level {
            Level::TRACE => ("TRACE", WHITE),
            Level::DEBUG => ("DEBUG", WHITE),
            Level::INFO => ("INFO", GREEN),
            Level::WARN => ("WARNING", YELLOW),
            Level::ERROR => ("ERROR", RED),
        };
        write_colored(writer, ansi, Some(color), text)
    }

    fn write_timestamp(&self, writer: &mut Writer<'_>, ansi: bool) -> fmt::Result {
        if ansi {
            writer.write_str(GREY)?;
        }
        if self.timer.format_time(writer).is_err() {
            writer.write_str("<unknown time>")?;
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        Ok(())
    }

    fn write_location(
        &self,
        writer: &mut Writer<'_>,
        file: Option<&str>,
        line: Option<u32>,
        full_path: bool,
        ansi: bool,
    ) -> fmt::Result {
        let Some(file) = file else {
            return Ok(());
        };
        let file = if full_path {
            file
        } else {
            shorten_file_path(file)
        };
        if ansi {
            writer.write_str(GREY)?;
        }
        match line {
            Some(line) => write!(writer, "[{file}:{line}]")?,
            None => write!(writer, "[{file}]")?,
        }
        if ansi {
            writer.write_str(RESET)?;
        }
        Ok(())
    }

    fn write_scope<S, N>(&self, ctx: &FmtContext<'_, S, N>, writer: &mut Writer<'_>) -> fmt::Result
    where
        S: Subscriber + for<'lookup> LookupSpan<'lookup>,
        N: for<'writer> FormatFields<'writer> + 'static,
    {
        let Some(scope) = ctx.event_scope() else {
            return Ok(());
        };

        let mut seen = false;
        for span in scope.from_root() {
            if seen {
                writer.write_str(":")?;
            }
            seen = true;
            writer.write_str(span.metadata().name())?;

            let ext = span.extensions();
            if let Some(fields) = ext.get::<FormattedFields<N>>()
                && !fields.is_empty()
            {
                write!(writer, "{{{fields}}}")?;
            }
        }

        if seen {
            writer.write_str(": ")?;
        }

        Ok(())
    }
}

impl<S, N> FormatEvent<S, N> for VllmEventFormatter
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
    N: for<'writer> FormatFields<'writer> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let meta = event.metadata();
        let ansi = writer.has_ansi_escapes();

        self.write_process_prefix(&mut writer, ansi)?;
        self.write_level(&mut writer, meta.level(), ansi)?;
        writer.write_char(' ')?;
        self.write_timestamp(&mut writer, ansi)?;
        writer.write_char(' ')?;
        // Use the full file path only when DEBUG (or more verbose) is enabled anywhere,
        // independent of the level of this particular event. Filenames alone are often
        // ambiguous, but full paths are too noisy for normal INFO-level operation.
        let full_path = LevelFilter::current() >= LevelFilter::DEBUG;
        self.write_location(&mut writer, meta.file(), meta.line(), full_path, ansi)?;
        writer.write_char(' ')?;
        self.write_scope(ctx, &mut writer)?;
        ctx.format_fields(writer.by_ref(), event)?;
        writer.write_char('\n')
    }
}

/// Shorten a source file path for log output while preserving enough context
/// for common Rust entrypoint and module filenames.
///
/// - For `mod.rs`, keep the parent directory as `parent/mod.rs`.
/// - For `src/lib.rs` and `src/main.rs`, keep one additional component as `crate/src/lib.rs` or
///   `crate/src/main.rs` when available.
/// - Other files are displayed as just the basename.
fn shorten_file_path(file: &str) -> &str {
    let mut parts = file.rsplit('/');
    let name = parts.next().unwrap_or(file);
    let parent = parts.next();
    let grandparent = parts.next();

    let Some(parent) = parent else {
        return file;
    };

    if name == "mod.rs" {
        return &file[file.len() - parent.len() - 1 - name.len()..];
    }

    if !matches!(name, "lib.rs" | "main.rs") || parent != "src" {
        return name;
    }
    let Some(grandparent) = grandparent else {
        return file;
    };

    &file[file.len() - grandparent.len() - 1 - parent.len() - 1 - name.len()..]
}

fn write_colored(
    writer: &mut Writer<'_>,
    ansi: bool,
    color: Option<&str>,
    text: &str,
) -> fmt::Result {
    if ansi {
        if let Some(color) = color {
            writer.write_str(color)?;
        }
        writer.write_str(text)?;
        if color.is_some() {
            writer.write_str(RESET)?;
        }
        return Ok(());
    }

    writer.write_str(text)
}

/// Map a Python logging level name to the corresponding Rust tracing level.
fn map_python_log_level(level: &str) -> LevelFilter {
    match level.to_ascii_uppercase().as_str() {
        "CRITICAL" | "FATAL" => LevelFilter::ERROR,
        "ERROR" => LevelFilter::ERROR,
        "WARNING" | "WARN" => LevelFilter::WARN,
        "INFO" => LevelFilter::INFO,
        "DEBUG" => LevelFilter::DEBUG,
        "NOTSET" => LevelFilter::TRACE,
        _ => LevelFilter::INFO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn repeated_tracing_initialization_reuses_the_writer() {
        const CHILD_ENV: &str = "VLLM_REPEATED_LOG_INIT_TEST_CHILD";
        if env::var_os(CHILD_ENV).is_some() {
            let writers = || {
                std::fs::read_dir("/proc/self/task")
                    .unwrap()
                    .filter_map(Result::ok)
                    .filter(|entry| {
                        std::fs::read_to_string(entry.path().join("comm"))
                            .is_ok_and(|name| name.trim() == "vllm-log-writer")
                    })
                    .count()
            };
            let first = init_tracing("First");
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
            let callers: Vec<_> = (0..8)
                .map(|_| {
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        barrier.wait();
                        init_tracing("Second")
                    })
                })
                .collect();
            let guards: Vec<_> = callers.into_iter().map(|t| t.join().unwrap()).collect();
            assert_eq!(writers(), 1);
            drop(first);
            assert_eq!(writers(), 1);
            tracing::warn!("the shared writer remains active");
            drop(guards);
            assert_eq!(writers(), 0);
            return;
        }

        let result = std::process::Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::repeated_tracing_initialization_reuses_the_writer",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }

    #[test]
    fn blocked_stderr_does_not_block_logging_callers() {
        const CHILD_ENV: &str = "VLLM_BLOCKED_LOG_TEST_CHILD";
        const DONE: &str = "VLLM_BLOCKED_LOG_TEST_DONE";
        if env::var_os(CHILD_ENV).is_some() {
            let _guard = init_tracing("BlockedLogTest");
            let message = "x".repeat(4096);
            for _ in 0..9000 {
                tracing::warn!("{message}");
            }
            println!("{DONE}");
            return;
        }

        use std::io::{BufRead as _, BufReader};
        use std::process::{Command, Stdio};
        use std::sync::mpsc;
        use std::time::Duration;

        let mut child = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "tests::blocked_stderr_does_not_block_logging_callers",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .env("VLLM_LOGGING_LEVEL", "INFO")
            .env_remove("RUST_LOG")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let _blocked_stderr = child.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if line.contains(DONE) {
                    let _ = tx.send(());
                    break;
                }
            }
        });
        let completed = rx.recv_timeout(Duration::from_secs(10)).is_ok();
        let _ = child.kill();
        let _ = child.wait();
        assert!(completed, "logging blocked while stderr was not being read");
    }

    #[test]
    fn formatter_prefix_uses_process_label() {
        let formatter = VllmEventFormatter::new("Bench");

        assert_eq!(formatter.prefix, format!("(Bench pid={})", process::id()));
    }

    #[test]
    fn rust_log_target_overrides_are_merged_with_vllm_default_level() {
        let filter = build_targets_filter(Some("DEBUG"), Some("hyper=warn,tower=error"));

        assert_eq!(filter.to_string(), "tower=error,hyper=warn,debug");
    }

    #[test]
    fn rust_log_default_level_overrides_vllm_default_level() {
        let filter = build_targets_filter(Some("DEBUG"), Some("warn,hyper=info"));

        assert_eq!(filter.to_string(), "hyper=info,warn");
    }

    #[test]
    fn invalid_vllm_level_falls_back_to_info() {
        let filter = build_targets_filter(Some("bogus"), None);

        assert_eq!(filter.to_string(), "info");
    }

    #[test]
    fn location_path_uses_filename_for_non_ambiguous_files() {
        assert_eq!(shorten_file_path("src/cmd/src/logging.rs"), "logging.rs");
        assert_eq!(shorten_file_path("src/chat/lib.rs"), "lib.rs");
        assert_eq!(shorten_file_path("src/chat/main.rs"), "main.rs");
        assert_eq!(shorten_file_path("src/chat/src/xmod.rs"), "xmod.rs");
    }

    #[test]
    fn location_path_keeps_more_context_for_common_entrypoint_filenames() {
        assert_eq!(shorten_file_path("src/lib.rs"), "src/lib.rs");
        assert_eq!(shorten_file_path("src/chat/src/lib.rs"), "chat/src/lib.rs");
        assert_eq!(shorten_file_path("src/cmd/src/main.rs"), "cmd/src/main.rs");
        assert_eq!(shorten_file_path("mod.rs"), "mod.rs");
        assert_eq!(shorten_file_path("src/chat/src/tool/mod.rs"), "tool/mod.rs");
    }
}
