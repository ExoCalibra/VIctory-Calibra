//! How Windows shares the card between us and the other programs drawing on
//! it (PR Marvisak/VIctory#3921). Over 61 runs the twelve unchanged passes
//! took from 24 to 52 ms a frame with the same work and bytes, and the slow
//! runs were the ones with other programs busy on the card beside the game.
//! Every pass slows, the long dispatches most, which is what sharing the card
//! in time slices looks like.
//!
//! The drawing queue is made at high priority (`VICTORY_QUEUE_HIGH=0`:
//! normal). The whole process gets the high class in the card's scheduler,
//! which needs no admin (`VICTORY_GPU_PRIO=0` or `normal`: left alone,
//! `above`: above normal).

use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_QUEUE_PRIORITY_HIGH, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL};

pub(crate) fn drawing_queue() -> i32 {
    let high = std::env::var("VICTORY_QUEUE_HIGH").as_deref() != Ok("0");
    tracing::info!(high, "the drawing queue's priority");
    if high {
        D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
    } else {
        D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0
    }
}

/// Sets the process's class in the card's scheduler once, from `VICTORY_GPU_PRIO`.
pub(crate) fn process_class() {
    // D3DKMT_SCHEDULINGPRIORITYCLASS: 2 normal, 3 above normal, 4 high (5, realtime, needs admin)
    let class = match std::env::var("VICTORY_GPU_PRIO").as_deref() {
        Ok("0") | Ok("normal") => return,
        Ok("above") => 3,
        _ => 4,
    };
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    type SetClass = unsafe extern "system" fn(*mut core::ffi::c_void, i32) -> i32;
    // SAFETY: gdi32 is loaded in every process that draws; the entry point has
    // this signature and takes the current process pseudo handle.
    let status = unsafe {
        let gdi = LoadLibraryA(c"gdi32.dll".as_ptr().cast());
        match GetProcAddress(gdi, c"D3DKMTSetProcessSchedulingPriorityClass".as_ptr().cast()) {
            Some(f) => std::mem::transmute::<unsafe extern "system" fn() -> isize, SetClass>(f)(GetCurrentProcess(), class),
            None => -1,
        }
    };
    tracing::info!(class, status = format_args!("{status:#x}"), "the process's class in the card's scheduler");
}
