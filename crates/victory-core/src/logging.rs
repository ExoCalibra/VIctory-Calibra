//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.
//!
//! `VICTORY_LOG_FILE=<path>`: every line is added to that file too, without
//! colours (`victory play` names one for each start).
//!
//! Lines are written by a thread of their own: the thread that logs only
//! hands its formatted line over. Written where they were logged, every line
//! was a write to the console's pipe on that thread, which a launcher that
//! reads the pipe line by line (`play-foxhound.ps1`) held up when it fell
//! behind: the submitting thread and the title's threads stood in a log
//! call, and the frames' statistics, some eighty lines every five seconds,
//! were a hitch of 30-40 ms in every five-second window (RTX 5060 Laptop,
//! Ryzen 7 H 260). A line that finds the queue full is dropped and counted,
//! never waited for. `VICTORY_LOG_SYNC=1`: written where they are logged,
//! as before.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// Lines waiting for the writing thread at most.
const QUEUE: usize = 16_384;

/// Lines dropped because the queue was full, since the last time that was said.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Handle to the async writer queue so [`flush`] can drain all pending lines
/// and sync the log file before fatal termination (`TerminateProcess` / `abort`).
static ASYNC_QUEUE: OnceLock<SyncSender<Msg>> = OnceLock::new();

/// Handle to the synchronous log file when `VICTORY_LOG_SYNC=1` is active.
static SYNC_FILE: OnceLock<Arc<Mutex<std::fs::File>>> = OnceLock::new();

/// Where a line goes.
#[derive(Clone, Copy)]
enum To {
    Console,
    File,
}

enum Msg {
    Line(To, Vec<u8>),
    Flush(SyncSender<()>),
}

/// A formatted line on its way to the writing thread: sent when the layer is
/// done writing it (dropped).
struct Line {
    to: To,
    bytes: Vec<u8>,
    queue: SyncSender<Msg>,
}

impl Write for Line {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if self.bytes.is_empty() {
            return;
        }
        let bytes = std::mem::take(&mut self.bytes);
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) =
            self.queue.try_send(Msg::Line(self.to, bytes))
        {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Makes a [`Line`] for each event, for one destination.
struct Queued {
    to: To,
    queue: SyncSender<Msg>,
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Queued {
    type Writer = Line;
    fn make_writer(&'a self) -> Line {
        Line {
            to: self.to,
            bytes: Vec::with_capacity(256),
            queue: self.queue.clone(),
        }
    }
}

/// The writing thread: lines in the order they were handed over, to the
/// console and the file; a note of lines dropped, when there were some.
fn write_lines(lines: Receiver<Msg>, mut file: Option<std::fs::File>) {
    let mut console = std::io::stderr();
    while let Ok(msg) = lines.recv() {
        match msg {
            Msg::Line(To::Console, bytes) => {
                let _ = console.write_all(&bytes);
            }
            Msg::Line(To::File, bytes) => {
                if let Some(file) = file.as_mut() {
                    let _ = file.write_all(&bytes);
                }
            }
            Msg::Flush(done) => {
                let dropped = DROPPED.swap(0, Ordering::Relaxed);
                if dropped > 0 {
                    let note =
                        format!("[log] {dropped} lines dropped: the writing thread fell behind\n");
                    let _ = console.write_all(note.as_bytes());
                    if let Some(file) = file.as_mut() {
                        let _ = file.write_all(note.as_bytes());
                    }
                }
                let _ = console.flush();
                if let Some(file) = file.as_mut() {
                    let _ = file.flush();
                    let _ = file.sync_data();
                }
                let _ = done.try_send(());
                continue;
            }
        }
        let dropped = DROPPED.swap(0, Ordering::Relaxed);
        if dropped > 0 {
            let note = format!("[log] {dropped} lines dropped: the writing thread fell behind\n");
            let _ = console.write_all(note.as_bytes());
            if let Some(file) = file.as_mut() {
                let _ = file.write_all(note.as_bytes());
            }
        }
    }
}

/// Drains all queued log lines on the background `victory-log` writer thread
/// and flushes/syncs both `stderr` and `VICTORY_LOG_FILE` (bounded by a 2 s
/// timeout so a wedged console pipe can never hang crash termination).
pub fn flush() {
    if let Some(queue) = ASYNC_QUEUE.get() {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut msg = Msg::Flush(done_tx);
        loop {
            match queue.try_send(msg) {
                Ok(()) => {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    let _ = done_rx.recv_timeout(remaining);
                    break;
                }
                Err(TrySendError::Full(returned)) => {
                    if std::time::Instant::now() >= deadline {
                        break;
                    }
                    msg = returned;
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(TrySendError::Disconnected(_)) => break,
            }
        }
    }
    if let Some(file) = SYNC_FILE.get()
        && let Ok(mut guard) = file.try_lock()
    {
        let _ = guard.flush();
        let _ = guard.sync_data();
    }
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
}

pub fn init(default_level: &str) {
    let filter = std::env::var("VICTORY_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    // (Opened again right after it was made: a virus scanner may hold a new
    // file for a moment, so a refusal is tried again a few times.)
    let open = |path: &std::ffi::OsString| {
        let mut tries = 0;
        loop {
            match std::fs::OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => return Some(file),
                Err(_) if tries < 20 => {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => {
                    eprintln!(
                        "VICTORY_LOG_FILE: no log file ({e}); this run logs to this window only"
                    );
                    return None;
                }
            }
        }
    };
    let file = std::env::var_os("VICTORY_LOG_FILE")
        .filter(|path| !path.is_empty())
        .and_then(|path| open(&path));
    let sync = std::env::var_os("VICTORY_LOG_SYNC").is_some_and(|v| v == "1");
    if !sync {
        let (queue, lines) = std::sync::mpsc::sync_channel::<Msg>(QUEUE);
        let has_file = file.is_some();
        let writer_file = file;
        let started = std::thread::Builder::new()
            .name("victory-log".to_owned())
            .spawn(move || write_lines(lines, writer_file))
            .is_ok();
        if started {
            let _ = ASYNC_QUEUE.set(queue.clone());
            let file_layer = has_file.then(|| {
                tracing_subscriber::fmt::layer()
                    .with_target(true)
                    .with_ansi(false)
                    .with_writer(Queued {
                        to: To::File,
                        queue: queue.clone(),
                    })
            });
            let _ = tracing_subscriber::registry()
                .with(CAP)
                .with(filter)
                .with(
                    tracing_subscriber::fmt::layer()
                        .with_target(true)
                        .with_writer(Queued {
                            to: To::Console,
                            queue,
                        }),
                )
                .with(file_layer)
                .try_init();
            return;
        }
        // No thread for the lines: written where they are logged after all
        // (the file was handed to the thread that did not start).
        let file = std::env::var_os("VICTORY_LOG_FILE")
            .filter(|path| !path.is_empty())
            .and_then(|path| open(&path));
        init_sync(filter, file);
        return;
    }
    init_sync(filter, file);
}

struct SyncFileWriter(Arc<Mutex<std::fs::File>>);

struct SyncFileGuard<'a>(std::sync::MutexGuard<'a, std::fs::File>);

impl Write for SyncFileGuard<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for SyncFileWriter {
    type Writer = SyncFileGuard<'a>;
    fn make_writer(&'a self) -> Self::Writer {
        SyncFileGuard(self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// Lines written where they are logged (`VICTORY_LOG_SYNC=1`), as before.
fn init_sync(filter: EnvFilter, file: Option<std::fs::File>) {
    let file = file.map(|file| {
        let shared = Arc::new(Mutex::new(file));
        let _ = SYNC_FILE.set(shared.clone());
        tracing_subscriber::fmt::layer()
            .with_target(true)
            .with_ansi(false)
            .with_writer(SyncFileWriter(shared))
    });
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .with(file)
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flush_drains_async_writer_to_disk() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("crash_flush.log");
        let file = std::fs::File::create(&log_path).unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel::<Msg>(64);
        let handle = std::thread::spawn(move || write_lines(rx, Some(file)));
        tx.send(Msg::Line(To::File, b"device removed: 0x887A0005\n".to_vec()))
            .unwrap();
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        tx.send(Msg::Flush(ack_tx)).unwrap();
        ack_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let written = std::fs::read_to_string(&log_path).unwrap();
        assert_eq!(written, "device removed: 0x887A0005\n");
        drop(tx);
        handle.join().unwrap();
    }
}
