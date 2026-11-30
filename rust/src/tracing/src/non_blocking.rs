// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fs::File;
use std::io::{self, Write};
use std::os::fd::AsFd as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use tracing_subscriber::fmt::MakeWriter;
use vllm_metrics::{METRICS, U64Counter};

const MAX_QUEUED_RECORDS: usize = 8192;
const MAX_QUEUED_BYTES: usize = 16 * 1024 * 1024;
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(500);

enum Message {
    Record(Vec<u8>),
    Shutdown(SyncSender<()>),
}

struct State {
    pending_bytes: AtomicUsize,
    unreported_drops: AtomicU64,
    dropped: U64Counter,
    write_errors: U64Counter,
    max_bytes: usize,
}

#[derive(Clone)]
pub(crate) struct NonBlockingWriter {
    sender: SyncSender<Message>,
    state: Arc<State>,
}

/// Flushes pending logs briefly on normal shutdown without waiting on a blocked sink.
#[must_use = "the tracing guard must live until the process exits"]
pub struct TracingGuard {
    inner: Option<Arc<TracingGuardInner>>,
}

pub(crate) struct TracingGuardInner {
    sender: SyncSender<Message>,
    worker: Option<JoinHandle<()>>,
}

impl TracingGuard {
    pub(crate) fn downgrade(&self) -> Weak<TracingGuardInner> {
        self.inner.as_ref().map_or_else(Weak::new, Arc::downgrade)
    }

    pub(crate) fn from_weak(inner: &Weak<TracingGuardInner>) -> Self {
        Self {
            inner: inner.upgrade(),
        }
    }
}

impl Drop for TracingGuardInner {
    fn drop(&mut self) {
        let (finished, done) = mpsc::sync_channel(1);
        if self.sender.try_send(Message::Shutdown(finished)).is_ok()
            && done.recv_timeout(SHUTDOWN_TIMEOUT).is_ok()
            && let Some(worker) = self.worker.take()
        {
            let _ = worker.join();
        }
    }
}

impl Write for NonBlockingWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let len = bytes.len();
        let reserved = self.state.pending_bytes.fetch_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |pending| pending.checked_add(len).filter(|&total| total <= self.state.max_bytes),
        );
        if reserved.is_err() {
            self.drop_record();
        } else if self.sender.try_send(Message::Record(bytes.to_vec())).is_err() {
            self.state.pending_bytes.fetch_sub(len, Ordering::Relaxed);
            self.drop_record();
        }
        // Log output is best effort: an error here makes tracing write another
        // error to stderr on the request thread, which could itself block.
        Ok(len)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl NonBlockingWriter {
    fn drop_record(&self) {
        self.state.dropped.inc();
        self.state.unreported_drops.fetch_add(1, Ordering::Relaxed);
    }
}

impl<'a> MakeWriter<'a> for NonBlockingWriter {
    type Writer = Self;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

pub(crate) fn stderr(process_label: &str) -> (NonBlockingWriter, TracingGuard) {
    let stderr = io::stderr();
    // A duplicated descriptor avoids holding Rust's global stderr lock while
    // the output destination is blocked.
    let output: Box<dyn Write + Send> = match stderr.as_fd().try_clone_to_owned() {
        Ok(fd) => Box::new(File::from(fd)),
        Err(_) => Box::new(stderr),
    };
    start(
        output,
        process_label,
        MAX_QUEUED_RECORDS,
        MAX_QUEUED_BYTES,
        METRICS.api_server.rust_log_dropped.clone(),
        METRICS.api_server.rust_log_write_errors.clone(),
    )
}

fn start(
    mut output: Box<dyn Write + Send>,
    process_label: &str,
    max_records: usize,
    max_bytes: usize,
    dropped: U64Counter,
    write_errors: U64Counter,
) -> (NonBlockingWriter, TracingGuard) {
    let (sender, receiver) = mpsc::sync_channel(max_records);
    let state = Arc::new(State {
        pending_bytes: AtomicUsize::new(0),
        unreported_drops: AtomicU64::new(0),
        dropped,
        write_errors,
        max_bytes,
    });
    let worker_state = Arc::clone(&state);
    let label = process_label.to_owned();
    let worker = thread::Builder::new()
        .name("vllm-log-writer".to_owned())
        .spawn(move || {
            while let Ok(message) = receiver.recv() {
                match message {
                    Message::Record(record) => {
                        if output.write_all(&record).is_err() {
                            worker_state.write_errors.inc();
                        }
                        worker_state.pending_bytes.fetch_sub(record.len(), Ordering::Relaxed);
                        let dropped = worker_state.unreported_drops.swap(0, Ordering::Relaxed);
                        if dropped != 0 {
                            let notice = format!(
                                "({label} pid={}) WARNING async log queue dropped {dropped} records\n",
                                std::process::id()
                            );
                            if output.write_all(notice.as_bytes()).is_err() {
                                worker_state.write_errors.inc();
                            }
                        }
                    }
                    Message::Shutdown(finished) => {
                        if output.flush().is_err() {
                            worker_state.write_errors.inc();
                        }
                        let _ = finished.send(());
                        break;
                    }
                }
            }
        })
        .expect("failed to spawn the async log writer");
    (
        NonBlockingWriter {
            sender: sender.clone(),
            state,
        },
        TracingGuard {
            inner: Some(Arc::new(TracingGuardInner {
                sender,
                worker: Some(worker),
            })),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BlockOnce {
        entered: Option<SyncSender<()>>,
        release: mpsc::Receiver<()>,
        written: mpsc::Sender<Vec<u8>>,
    }

    impl Write for BlockOnce {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(entered) = self.entered.take() {
                entered.send(()).unwrap();
                self.release.recv().unwrap();
            }
            self.written.send(buf.to_vec()).unwrap();
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn bounded_queue_drops_and_reports_records_without_blocking_callers() {
        let (entered_tx, entered_rx) = mpsc::sync_channel(0);
        let (release_tx, release_rx) = mpsc::sync_channel(0);
        let (written_tx, written_rx) = mpsc::channel();
        let dropped = U64Counter::default();
        let errors = U64Counter::default();
        let (mut writer, guard) = start(
            Box::new(BlockOnce {
                entered: Some(entered_tx),
                release: release_rx,
                written: written_tx,
            }),
            "Test",
            2,
            32,
            dropped.clone(),
            errors.clone(),
        );

        writer.write_all(b"first\n").unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        writer.write_all(b"second\n").unwrap();
        writer.write_all(b"third\n").unwrap();
        writer.write_all(b"queue full\n").unwrap();
        writer.write_all(&[b'x'; 33]).unwrap();
        assert_eq!(dropped.get(), 2);

        release_tx.send(()).unwrap();
        let written: Vec<_> = (0..4)
            .map(|_| written_rx.recv_timeout(Duration::from_secs(2)).unwrap())
            .collect();
        drop(guard);
        assert_eq!(written[0], b"first\n");
        assert!(String::from_utf8_lossy(&written[1]).contains("dropped 2 records"));
        assert_eq!(written[2], b"second\n");
        assert_eq!(written[3], b"third\n");
        assert_eq!(writer.state.pending_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(errors.get(), 0);
    }

    #[test]
    fn shutdown_does_not_wait_indefinitely_for_a_blocked_sink() {
        let (entered_tx, entered_rx) = mpsc::sync_channel(0);
        let (release_tx, release_rx) = mpsc::sync_channel(0);
        let (written_tx, _written_rx) = mpsc::channel();
        let (mut writer, guard) = start(
            Box::new(BlockOnce {
                entered: Some(entered_tx),
                release: release_rx,
                written: written_tx,
            }),
            "Test",
            2,
            32,
            U64Counter::default(),
            U64Counter::default(),
        );
        writer.write_all(b"blocked\n").unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let (finished_tx, finished_rx) = mpsc::channel();
        thread::spawn(move || {
            drop(guard);
            finished_tx.send(()).unwrap();
        });
        let finished = finished_rx.recv_timeout(Duration::from_secs(2)).is_ok();
        release_tx.send(()).unwrap();
        assert!(finished, "shutdown waited indefinitely for the log sink");
    }

    #[test]
    fn output_errors_are_counted_without_failing_callers() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("broken output"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let errors = U64Counter::default();
        let (mut writer, guard) = start(
            Box::new(Broken),
            "Test",
            2,
            32,
            U64Counter::default(),
            errors.clone(),
        );
        writer.write_all(b"record\n").unwrap();
        drop(guard);
        assert_eq!(errors.get(), 1);
    }
}
