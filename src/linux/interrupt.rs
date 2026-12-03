//! SIGINT cancels an in-flight local inference request. Closing the server also
//! wakes a blocking HTTP read during prompt evaluation, before the first token.
use std::{
    io,
    sync::atomic::{AtomicI32, Ordering},
};

static SERVER: AtomicI32 = AtomicI32::new(0);

extern "C" fn interrupt(_: libc::c_int) {
    let pid = SERVER.swap(-1, Ordering::SeqCst);
    if pid > 0 {
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
}

pub struct Inference(libc::sigaction);

impl Inference {
    pub fn watch(pid: u32) -> io::Result<Self> {
        unsafe {
            let mut handler: libc::sigaction = std::mem::zeroed();
            handler.sa_sigaction = interrupt as *const () as usize;
            libc::sigemptyset(&mut handler.sa_mask);
            let mut previous = std::mem::zeroed();
            SERVER.store(pid as i32, Ordering::SeqCst);
            if libc::sigaction(libc::SIGINT, &handler, &mut previous) != 0 {
                SERVER.store(0, Ordering::SeqCst);
                return Err(io::Error::last_os_error());
            }
            Ok(Self(previous))
        }
    }
    pub fn cancelled(&self) -> bool {
        SERVER.load(Ordering::SeqCst) == -1
    }
}

impl Drop for Inference {
    fn drop(&mut self) {
        unsafe {
            libc::sigaction(libc::SIGINT, &self.0, std::ptr::null_mut());
        }
        SERVER.store(0, Ordering::SeqCst);
    }
}
