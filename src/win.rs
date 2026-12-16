//! Tiny Windows FFI: load a DLL and look up its functions (no crates).

use std::ffi::c_void;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn GetLastError() -> u32;
}

/// Search the DLL's own folder for its dependencies (needed for DLLs outside System32).
pub const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
/// Look only in Windows' own System32 folder (a same-named DLL anywhere else is never picked up).
pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

pub struct Library(*mut c_void);
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub fn open(path: &str, flags: u32) -> Result<Library, String> {
        let w: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), flags) };
        if h.is_null() {
            return Err(format!("cannot load {} (Windows error {})", path, unsafe { GetLastError() }));
        }
        Ok(Library(h))
    }

    /// Address of an exported function. The library is never unloaded, so the address stays valid.
    pub fn sym(&self, name: &str) -> Result<*mut c_void, String> {
        let mut n = name.as_bytes().to_vec();
        n.push(0);
        let p = unsafe { GetProcAddress(self.0, n.as_ptr()) };
        if p.is_null() {
            Err(format!("function {} not found", name))
        } else {
            Ok(p)
        }
    }
}
