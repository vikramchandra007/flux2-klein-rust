//! Build-time tool: compiles kernels/kernels.cu to PTX text with NVRTC (NVIDIA's compiler DLL).
//! The PTX is then compiled into stills.exe, so the finished engine needs only the NVIDIA driver.
//!
//! usage: ptxgen <path\to\nvrtc64_*.dll> <kernels.cu> <kernels.ptx> [compute_80]

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn GetLastError() -> u32;
}

type Prog = *mut c_void;

fn sym(h: *mut c_void, name: &str) -> *mut c_void {
    let mut n = name.as_bytes().to_vec();
    n.push(0);
    let p = unsafe { GetProcAddress(h, n.as_ptr()) };
    if p.is_null() {
        eprintln!("NVRTC function {} not found", name);
        std::process::exit(2);
    }
    p
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: ptxgen <nvrtc dll> <in.cu> <out.ptx> [arch]");
        std::process::exit(2);
    }
    let arch = args.get(4).cloned().unwrap_or_else(|| "compute_80".to_string());
    let w: Vec<u16> = args[1].encode_utf16().chain(std::iter::once(0)).collect();
    let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), 0x8) };
    if h.is_null() {
        eprintln!("cannot load {} (Windows error {})", args[1], unsafe { GetLastError() });
        std::process::exit(2);
    }
    // NVRTC loads its helper (nvrtc-builtins64_*.dll) by bare name only when compiling, and Windows does not search
    // NVRTC's own folder then. Load it from that folder first, so the bare-name lookup finds the loaded copy.
    if let Some(dir) = std::path::Path::new(&args[1]).parent() {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_lowercase();
                if name.starts_with("nvrtc-builtins") && name.ends_with(".dll") {
                    let p: Vec<u16> = e.path().to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect();
                    if unsafe { LoadLibraryExW(p.as_ptr(), std::ptr::null_mut(), 0x8) }.is_null() {
                        eprintln!("cannot load {} (Windows error {})", e.path().display(), unsafe { GetLastError() });
                        std::process::exit(2);
                    }
                }
            }
        }
    }
    unsafe {
        let version: extern "system" fn(*mut i32, *mut i32) -> i32 = std::mem::transmute(sym(h, "nvrtcVersion"));
        let create: extern "system" fn(*mut Prog, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char) -> i32 =
            std::mem::transmute(sym(h, "nvrtcCreateProgram"));
        let compile: extern "system" fn(Prog, i32, *const *const c_char) -> i32 = std::mem::transmute(sym(h, "nvrtcCompileProgram"));
        let log_size: extern "system" fn(Prog, *mut usize) -> i32 = std::mem::transmute(sym(h, "nvrtcGetProgramLogSize"));
        let get_log: extern "system" fn(Prog, *mut c_char) -> i32 = std::mem::transmute(sym(h, "nvrtcGetProgramLog"));
        let ptx_size: extern "system" fn(Prog, *mut usize) -> i32 = std::mem::transmute(sym(h, "nvrtcGetPTXSize"));
        let get_ptx: extern "system" fn(Prog, *mut c_char) -> i32 = std::mem::transmute(sym(h, "nvrtcGetPTX"));
        let err_str: extern "system" fn(i32) -> *const c_char = std::mem::transmute(sym(h, "nvrtcGetErrorString"));

        let (mut ma, mut mi) = (0, 0);
        version(&mut ma, &mut mi);
        let src = std::fs::read_to_string(&args[2]).unwrap_or_else(|e| {
            eprintln!("cannot read {}: {}", args[2], e);
            std::process::exit(2)
        });
        let csrc = CString::new(src).unwrap();
        let cname = CString::new("kernels.cu").unwrap();
        let mut prog: Prog = std::ptr::null_mut();
        let r = create(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, std::ptr::null(), std::ptr::null());
        if r != 0 {
            eprintln!("nvrtcCreateProgram: {}", CStr::from_ptr(err_str(r)).to_string_lossy());
            std::process::exit(1);
        }
        // "sm_XX" builds finished GPU code (cubin) instead of PTX and prints each kernel's register / spill use
        let cubin = arch.starts_with("sm_");
        let mut opt_s = vec![
            format!("--gpu-architecture={}", arch),
            "--std=c++17".to_string(),
            "-default-device".to_string(),
            "-DNDEBUG".to_string(),
            "--extra-device-vectorization".to_string(),
        ];
        if cubin {
            opt_s.push("--ptxas-options=-v".to_string());
        }
        let opts: Vec<CString> = opt_s.iter().map(|s| CString::new(s.as_str()).unwrap()).collect();
        let optp: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();
        let t0 = std::time::Instant::now();
        let r = compile(prog, optp.len() as i32, optp.as_ptr());
        let mut n = 0usize;
        log_size(prog, &mut n);
        if n > 1 {
            let mut log = vec![0 as c_char; n];
            get_log(prog, log.as_mut_ptr());
            eprintln!("{}", CStr::from_ptr(log.as_ptr()).to_string_lossy());
        }
        if r != 0 {
            eprintln!("compile failed: {}", CStr::from_ptr(err_str(r)).to_string_lossy());
            std::process::exit(1);
        }
        if cubin {
            let cubin_size: extern "system" fn(Prog, *mut usize) -> i32 = std::mem::transmute(sym(h, "nvrtcGetCUBINSize"));
            let get_cubin: extern "system" fn(Prog, *mut c_char) -> i32 = std::mem::transmute(sym(h, "nvrtcGetCUBIN"));
            cubin_size(prog, &mut n);
            let mut bin = vec![0u8; n];
            get_cubin(prog, bin.as_mut_ptr() as *mut c_char);
            std::fs::write(&args[3], &bin).unwrap_or_else(|e| {
                eprintln!("cannot write {}: {}", args[3], e);
                std::process::exit(2)
            });
            println!("NVRTC {}.{}: {} -> {} ({} KB of GPU code for {}, {:.1} s)", ma, mi, args[2], args[3], bin.len() / 1024, arch, t0.elapsed().as_secs_f64());
            return;
        }
        ptx_size(prog, &mut n);
        let mut ptx = vec![0 as c_char; n];
        get_ptx(prog, ptx.as_mut_ptr());
        let text = CStr::from_ptr(ptx.as_ptr()).to_string_lossy().into_owned();
        std::fs::write(&args[3], &text).unwrap_or_else(|e| {
            eprintln!("cannot write {}: {}", args[3], e);
            std::process::exit(2)
        });
        println!(
            "NVRTC {}.{}: {} -> {} ({} KB of PTX for {}, {:.1} s)",
            ma,
            mi,
            args[2],
            args[3],
            text.len() / 1024,
            arch,
            t0.elapsed().as_secs_f64()
        );
    }
}
