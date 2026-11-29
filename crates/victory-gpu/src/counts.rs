//! Counters every draw adds to, kept per thread and summed when read.
//!
//! The draw and dispatch counts were atomics of the whole process, each added
//! to by every draw on all eight translating threads (two or three a draw):
//! the cache line of each went from core to core with every draw. Now each
//! thread adds to its own (its line stays in its core), and the log lines
//! sum the threads' when they are written, every few seconds.
//! `VICTORY_SPREAD_COUNTS=0`: the shared atomics, as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// The counters, by number.
pub(crate) const DRAWS: usize = 0;
pub(crate) const DRAWS_EVER: usize = 1;
pub(crate) const DISPATCHES: usize = 2;
pub(crate) const DRAWN: usize = 3;
pub(crate) const DISPATCHED: usize = 4;
pub(crate) const DROPPED: usize = 5;
/// Of [`DROPPED`], by reason (`crate::draw` `count_dropped`).
pub(crate) const DROPPED_NO_PIPELINE: usize = 6;
pub(crate) const DROPPED_LEFT_OUT: usize = 7;
pub(crate) const DROPPED_BIND: usize = 8;
/// The tests' own.
#[cfg(test)]
const TESTED: usize = 9;
const COUNTERS: usize = 10;

/// One thread's counters, on lines of their own.
#[repr(align(128))]
struct Local([AtomicU64; COUNTERS]);

/// Every thread's that ever counted (a thread's stay when it ends).
static THREADS: Mutex<Vec<Arc<Local>>> = Mutex::new(Vec::new());
/// Without [`spread`]: the shared ones.
static SHARED: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
/// What [`take`] has handed out of each so far.
static TAKEN: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

thread_local! {
    static LOCAL: Arc<Local> = {
        let local = Arc::new(Local([const { AtomicU64::new(0) }; COUNTERS]));
        THREADS.lock().unwrap_or_else(|e| e.into_inner()).push(local.clone());
        local
    };
}

fn spread() -> bool {
    crate::toggled!("VICTORY_SPREAD_COUNTS")
}

/// Adds `n` to counter `which`.
#[inline]
pub(crate) fn add(which: usize, n: u64) {
    if spread()
        && LOCAL
            .try_with(|l| {
                // (Only this thread writes it: no locked add.)
                let c = &l.0[which];
                c.store(c.load(Relaxed) + n, Relaxed);
            })
            .is_ok()
    {
        return;
    }
    SHARED[which].fetch_add(n, Relaxed);
}

/// Counter `which` since the start: all threads'.
pub(crate) fn total(which: usize) -> u64 {
    let threads = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    SHARED[which].load(Relaxed) + threads.iter().map(|t| t.0[which].load(Relaxed)).sum::<u64>()
}

/// Counter `which` since the last call (as a swap with 0 did).
pub(crate) fn take(which: usize) -> u64 {
    let now = total(which);
    now.saturating_sub(TAKEN[which].swap(now, Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight threads' adds all count, read whole or since the last take.
    #[test]
    fn every_threads_adds_are_summed() {
        let before = total(TESTED);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| (0..1000).for_each(|_| add(TESTED, 1)));
            }
        });
        assert_eq!(total(TESTED) - before, 8000);
        let _ = take(TESTED);
        add(TESTED, 5);
        assert_eq!(take(TESTED), 5);
        assert_eq!(take(TESTED), 0);
    }
}
