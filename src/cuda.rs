//! Direct use of the NVIDIA driver API (nvcuda.dll, installed with every NVIDIA driver).
//! No CUDA toolkit, no runtime library: kernels are PTX text compiled into this exe and JIT-compiled by the driver.

use crate::win::Library;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::os::raw::c_char;
use std::sync::OnceLock;

pub type CuResult = i32;
pub type DevPtr = u64;
type H = *mut c_void;

#[allow(non_snake_case)]
struct Api {
    cuInit: unsafe extern "system" fn(u32) -> CuResult,
    cuDriverGetVersion: unsafe extern "system" fn(*mut i32) -> CuResult,
    cuDeviceGet: unsafe extern "system" fn(*mut i32, i32) -> CuResult,
    cuDeviceGetName: unsafe extern "system" fn(*mut c_char, i32, i32) -> CuResult,
    cuDeviceGetAttribute: unsafe extern "system" fn(*mut i32, i32, i32) -> CuResult,
    cuDevicePrimaryCtxRetain: unsafe extern "system" fn(*mut H, i32) -> CuResult,
    cuCtxSetCurrent: unsafe extern "system" fn(H) -> CuResult,
    cuCtxSynchronize: unsafe extern "system" fn() -> CuResult,
    cuModuleLoadDataEx: unsafe extern "system" fn(*mut H, *const c_void, u32, *mut i32, *mut H) -> CuResult,
    cuModuleGetFunction: unsafe extern "system" fn(*mut H, H, *const c_char) -> CuResult,
    cuFuncSetAttribute: unsafe extern "system" fn(H, i32, i32) -> CuResult,
    cuLaunchKernel: unsafe extern "system" fn(H, u32, u32, u32, u32, u32, u32, u32, H, *mut H, *mut H) -> CuResult,
    cuMemAlloc: unsafe extern "system" fn(*mut DevPtr, usize) -> CuResult,
    cuMemFree: unsafe extern "system" fn(DevPtr) -> CuResult,
    cuMemcpyHtoD: unsafe extern "system" fn(DevPtr, *const c_void, usize) -> CuResult,
    cuMemcpyDtoH: unsafe extern "system" fn(*mut c_void, DevPtr, usize) -> CuResult,
    cuMemcpyDtoD: unsafe extern "system" fn(DevPtr, DevPtr, usize) -> CuResult,
    cuMemsetD8: unsafe extern "system" fn(DevPtr, u8, usize) -> CuResult,
    cuMemGetInfo: unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult,
    cuMemAllocHost: unsafe extern "system" fn(*mut H, usize) -> CuResult,
    cuMemFreeHost: unsafe extern "system" fn(H) -> CuResult,
    cuGetErrorName: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
}

static API: OnceLock<Api> = OnceLock::new();

fn api() -> &'static Api {
    API.get().expect("CUDA not initialised")
}

fn err_name(r: CuResult) -> String {
    let mut p: *const c_char = std::ptr::null();
    unsafe {
        if (api().cuGetErrorName)(r, &mut p) == 0 && !p.is_null() {
            return CStr::from_ptr(p).to_string_lossy().into_owned();
        }
    }
    format!("CUDA error {}", r)
}

fn check(r: CuResult, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{} failed: {}", what, err_name(r)))
    }
}

/// Panicking variant for calls that cannot fail in a working setup (copies, launches with checked shapes).
fn ok(r: CuResult, what: &str) {
    if let Err(e) = check(r, what) {
        panic!("{}", e);
    }
}

macro_rules! load {
    ($lib:expr, $name:literal) => {
        unsafe { std::mem::transmute($lib.sym($name)?) }
    };
}

pub struct Gpu {
    pub name: String,
    pub cc: (i32, i32),
    pub sms: i32,
    pub driver: i32,
    module: H,
    funcs: std::cell::RefCell<HashMap<&'static str, H>>,
}

/// One kernel argument. Pointers and 64-bit values take 8 bytes, the rest 4.
#[derive(Clone, Copy)]
pub enum Arg {
    P(DevPtr),
    I(i32),
    L(i64),
    F(f32),
}

impl Gpu {
    /// Loads the driver, opens GPU 0 and JIT-compiles the embedded PTX module.
    pub fn new(ptx: &str) -> Result<Gpu, String> {
        let lib = Library::open("nvcuda.dll", crate::win::LOAD_LIBRARY_SEARCH_SYSTEM32)?;
        let a = Api {
            cuInit: load!(lib, "cuInit"),
            cuDriverGetVersion: load!(lib, "cuDriverGetVersion"),
            cuDeviceGet: load!(lib, "cuDeviceGet"),
            cuDeviceGetName: load!(lib, "cuDeviceGetName"),
            cuDeviceGetAttribute: load!(lib, "cuDeviceGetAttribute"),
            cuDevicePrimaryCtxRetain: load!(lib, "cuDevicePrimaryCtxRetain"),
            cuCtxSetCurrent: load!(lib, "cuCtxSetCurrent"),
            cuCtxSynchronize: load!(lib, "cuCtxSynchronize"),
            cuModuleLoadDataEx: load!(lib, "cuModuleLoadDataEx"),
            cuModuleGetFunction: load!(lib, "cuModuleGetFunction"),
            cuFuncSetAttribute: load!(lib, "cuFuncSetAttribute"),
            cuLaunchKernel: load!(lib, "cuLaunchKernel"),
            cuMemAlloc: load!(lib, "cuMemAlloc_v2"),
            cuMemFree: load!(lib, "cuMemFree_v2"),
            cuMemcpyHtoD: load!(lib, "cuMemcpyHtoD_v2"),
            cuMemcpyDtoH: load!(lib, "cuMemcpyDtoH_v2"),
            cuMemcpyDtoD: load!(lib, "cuMemcpyDtoD_v2"),
            cuMemsetD8: load!(lib, "cuMemsetD8_v2"),
            cuMemGetInfo: load!(lib, "cuMemGetInfo_v2"),
            cuMemAllocHost: load!(lib, "cuMemAllocHost_v2"),
            cuMemFreeHost: load!(lib, "cuMemFreeHost"),
            cuGetErrorName: load!(lib, "cuGetErrorName"),
        };
        std::mem::forget(lib); // keep nvcuda.dll loaded for the life of the process
        let _ = API.set(a);
        let a = api();
        unsafe {
            check((a.cuInit)(0), "cuInit")?;
            let mut driver = 0;
            check((a.cuDriverGetVersion)(&mut driver), "cuDriverGetVersion")?;
            let mut dev = 0;
            check((a.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
            let mut nm = [0 as c_char; 256];
            check((a.cuDeviceGetName)(nm.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(nm.as_ptr()).to_string_lossy().into_owned();
            let attr = |id: i32| -> Result<i32, String> {
                let mut v = 0;
                check((a.cuDeviceGetAttribute)(&mut v, id, dev), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            let cc = (attr(75)?, attr(76)?);
            let sms = attr(16)?;
            let mut ctx: H = std::ptr::null_mut();
            check((a.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check((a.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            // JIT the PTX; on failure return the compiler's log
            let mut src = ptx.as_bytes().to_vec();
            src.push(0);
            let mut log = vec![0u8; 1 << 16];
            let mut opts = [5i32, 6]; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            let mut vals: [H; 2] = [log.as_mut_ptr() as H, log.len() as usize as H];
            let mut module: H = std::ptr::null_mut();
            let r = (a.cuModuleLoadDataEx)(&mut module, src.as_ptr() as *const c_void, 2, opts.as_mut_ptr(), vals.as_mut_ptr());
            if r != 0 {
                let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
                return Err(format!("PTX JIT failed ({}): {}", err_name(r), String::from_utf8_lossy(&log[..end])));
            }
            Ok(Gpu { name, cc, sms, driver, module, funcs: std::cell::RefCell::new(HashMap::new()) })
        }
    }

    fn func(&self, name: &'static str) -> H {
        if let Some(&f) = self.funcs.borrow().get(name) {
            return f;
        }
        let mut f: H = std::ptr::null_mut();
        let cname = std::ffi::CString::new(name).unwrap();
        ok(unsafe { (api().cuModuleGetFunction)(&mut f, self.module, cname.as_ptr()) }, name);
        self.funcs.borrow_mut().insert(name, f);
        f
    }

    /// Allows a kernel to use more than 48 KB of dynamic shared memory.
    pub fn set_max_smem(&self, name: &'static str, bytes: i32) {
        ok(unsafe { (api().cuFuncSetAttribute)(self.func(name), 8, bytes) }, "cuFuncSetAttribute");
    }

    pub fn launch(&self, name: &'static str, grid: (u32, u32, u32), block: (u32, u32, u32), smem: u32, args: &[Arg]) {
        let f = self.func(name);
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::P(p) => p,
                Arg::I(i) => i as u32 as u64,
                Arg::L(l) => l as u64,
                Arg::F(x) => x.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<H> = slots.iter_mut().map(|s| s as *mut u64 as H).collect();
        let r = unsafe {
            (api().cuLaunchKernel)(f, grid.0, grid.1, grid.2, block.0, block.1, block.2, smem, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        };
        ok(r, name);
    }

    pub fn sync(&self) {
        ok(unsafe { (api().cuCtxSynchronize)() }, "cuCtxSynchronize (a kernel failed)");
    }

    /// (free, total) bytes of graphics memory.
    pub fn mem_info(&self) -> (usize, usize) {
        let (mut f, mut t) = (0usize, 0usize);
        ok(unsafe { (api().cuMemGetInfo)(&mut f, &mut t) }, "cuMemGetInfo");
        (f, t)
    }
}

/// A block of graphics memory, freed on drop.
pub struct Buf {
    pub ptr: DevPtr,
    pub bytes: usize,
}

impl Buf {
    pub fn new(bytes: usize) -> Result<Buf, String> {
        let mut p: DevPtr = 0;
        let n = bytes.max(256);
        check(unsafe { (api().cuMemAlloc)(&mut p, n) }, &format!("allocating {:.1} MB of graphics memory", n as f64 / 1e6))?;
        Ok(Buf { ptr: p, bytes })
    }
    pub fn zeros(bytes: usize) -> Result<Buf, String> {
        let b = Buf::new(bytes)?;
        b.zero();
        Ok(b)
    }
    pub fn zero(&self) {
        ok(unsafe { (api().cuMemsetD8)(self.ptr, 0, self.bytes.max(1)) }, "cuMemsetD8");
    }
    pub fn upload<T: Copy>(data: &[T]) -> Result<Buf, String> {
        let bytes = std::mem::size_of_val(data);
        let b = Buf::new(bytes)?;
        b.write(0, data);
        Ok(b)
    }
    pub fn write<T: Copy>(&self, byte_off: usize, data: &[T]) {
        let n = std::mem::size_of_val(data);
        assert!(byte_off + n <= self.bytes, "write past end of buffer");
        if n > 0 {
            ok(unsafe { (api().cuMemcpyHtoD)(self.ptr + byte_off as u64, data.as_ptr() as *const c_void, n) }, "cuMemcpyHtoD");
        }
    }
    pub fn read<T: Copy + Default>(&self, byte_off: usize, count: usize) -> Vec<T> {
        let mut v = vec![T::default(); count];
        let n = count * std::mem::size_of::<T>();
        assert!(byte_off + n <= self.bytes, "read past end of buffer");
        if n > 0 {
            ok(unsafe { (api().cuMemcpyDtoH)(v.as_mut_ptr() as *mut c_void, self.ptr + byte_off as u64, n) }, "cuMemcpyDtoH");
        }
        v
    }
    pub fn read_all<T: Copy + Default>(&self) -> Vec<T> {
        self.read(0, self.bytes / std::mem::size_of::<T>())
    }
    pub fn at(&self, byte_off: usize) -> DevPtr {
        assert!(byte_off <= self.bytes);
        self.ptr + byte_off as u64
    }
}

pub fn memset0(ptr: DevPtr, bytes: usize) {
    if bytes > 0 {
        ok(unsafe { (api().cuMemsetD8)(ptr, 0, bytes) }, "cuMemsetD8");
    }
}

/// Copies `count` values starting at a device address back to the CPU.
pub fn read_dev<T: Copy + Default>(ptr: DevPtr, count: usize) -> Vec<T> {
    let mut v = vec![T::default(); count];
    let n = count * std::mem::size_of::<T>();
    if n > 0 {
        ok(unsafe { (api().cuMemcpyDtoH)(v.as_mut_ptr() as *mut c_void, ptr, n) }, "cuMemcpyDtoH");
    }
    v
}

pub fn read_f32(ptr: DevPtr, count: usize) -> Vec<f32> {
    read_dev(ptr, count)
}

pub fn copy_d2d(dst: DevPtr, src: DevPtr, bytes: usize) {
    if bytes > 0 {
        ok(unsafe { (api().cuMemcpyDtoD)(dst, src, bytes) }, "cuMemcpyDtoD");
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe {
            (api().cuMemFree)(self.ptr);
        }
    }
}

/// Page-locked host memory (fast uploads of big weight files).
pub struct HostBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
}

impl HostBuf {
    pub fn new(bytes: usize) -> Result<HostBuf, String> {
        let mut p: H = std::ptr::null_mut();
        check(unsafe { (api().cuMemAllocHost)(&mut p, bytes.max(1)) }, "allocating pinned host memory")?;
        Ok(HostBuf { ptr: p as *mut u8, bytes })
    }
    pub fn slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe {
            (api().cuMemFreeHost)(self.ptr as H);
        }
    }
}
