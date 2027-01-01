//! The reader as a module by itself, for the page's workers (sim/page/fly.js): bytes go into `room`, and `unpacked` says where the file is then.

/// Memory for a file of `size` bytes, which `unpacked` takes back.
#[unsafe(no_mangle)]
pub extern "C" fn room(size: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; size].into_boxed_slice()) as *mut u8
}

/// Unpacks what was put into `room`. Gives its place in the upper half and its size in the lower, 0 if it is broken. `gone` takes it back.
///
/// # Safety
/// `file` is from `room(size)`, and was not given before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unpacked(file: *mut u8, size: usize) -> u64 {
    // Safe: as the caller promises
    let file = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(file, size)) };
    let out = crate::unpack(&file).unwrap_or_default().into_boxed_slice();
    let size = out.len() as u64;
    (Box::into_raw(out) as *mut u8 as usize as u64) << 32 | size
}

/// # Safety
/// `file` and `size` are what `unpacked` gave, and were not given before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gone(file: *mut u8, size: usize) {
    // Safe: as the caller promises
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(file, size)) });
}
