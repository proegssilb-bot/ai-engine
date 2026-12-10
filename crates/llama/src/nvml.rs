//! NVML: the NVIDIA driver's own view of a card, loaded at runtime.
//!
//! A GPU whose CUDA context can't be created (a busy card) makes ggml's
//! `cudaMemGetInfo` fail and report 0/0, but the driver can still report the
//! card's memory without a context (#4). The library is loaded by name with
//! dlopen -- the pattern [`crate::pinned`] uses for libcudart -- so the crate
//! builds and runs without an NVIDIA driver; the handle is kept open and the
//! function pointers cached for the process.

use std::ffi::{CStr, CString, c_void};
use std::sync::OnceLock;

/// NVML's device handle (`nvmlDevice_t`): an opaque pointer.
type Handle = *mut c_void;

/// `nvmlDeviceGetMemoryInfo`'s output: three byte counts.
#[repr(C)]
struct MemoryInfo {
    total: u64,
    free: u64,
    used: u64,
}

/// The NVML entry points used here, resolved from the driver's library.
struct Nvml {
    init: unsafe extern "C" fn() -> libc::c_int,
    by_pci_bus_id: unsafe extern "C" fn(*const libc::c_char, *mut Handle) -> libc::c_int,
    get_memory_info: unsafe extern "C" fn(Handle, *mut MemoryInfo) -> libc::c_int,
    error_string: unsafe extern "C" fn(libc::c_int) -> *const libc::c_char,
}

static NVML: OnceLock<Option<Nvml>> = OnceLock::new();

/// The driver's library, loaded once; `None` when there is none (no NVIDIA
/// driver, or a CPU-only host).
fn load() -> Option<&'static Nvml> {
    NVML.get_or_init(|| {
        // SAFETY: dlopen takes NUL-terminated names and returns a handle or
        // null; RTLD_NOW resolves everything eagerly. The library is never
        // closed, so anything resolved from it stays valid.
        let lib = unsafe {
            [c"libnvidia-ml.so.1", c"libnvidia-ml.so"]
                .iter()
                .map(|n| libc::dlopen(n.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL))
                .find(|h| !h.is_null())?
        };
        // SAFETY: each symbol is resolved by the name NVML's header gives it
        // and transmuted to exactly the signature its field expects (nvmlReturn_t
        // being a C int, handles opaque pointers); a symbol that isn't there
        // makes the library unusable here, so it counts as not loaded.
        unsafe {
            Some(Nvml {
                init: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> libc::c_int>(
                    dlsym(lib, c"nvmlInit_v2")?,
                ),
                by_pci_bus_id: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*const libc::c_char, *mut Handle) -> libc::c_int,
                >(dlsym(lib, c"nvmlDeviceGetHandleByPciBusId_v2")?),
                get_memory_info: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(Handle, *mut MemoryInfo) -> libc::c_int,
                >(dlsym(lib, c"nvmlDeviceGetMemoryInfo")?),
                error_string: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(libc::c_int) -> *const libc::c_char,
                >(dlsym(lib, c"nvmlErrorString")?),
            })
        }
    })
    .as_ref()
}

/// dlsym one symbol of the loaded library.
fn dlsym(lib: *mut c_void, name: &CStr) -> Option<*mut c_void> {
    // SAFETY: dlsym takes an open library handle and a NUL-terminated name;
    // it returns the symbol's address, or null.
    let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
    (!p.is_null()).then_some(p)
}

/// nvmlInit_v2's result, once per process.
static INIT: OnceLock<Result<(), String>> = OnceLock::new();

fn init(n: &Nvml) -> Result<(), String> {
    INIT.get_or_init(|| {
        // SAFETY: nvmlInit_v2 has no preconditions beyond the loaded library;
        // it initialises the driver's management interface for the process.
        let err = unsafe { (n.init)() };
        if err == 0 {
            Ok(())
        } else {
            Err(error_string(n, err))
        }
    })
    .clone()
}

/// The card at `pci_bus_id`'s memory, as (free, total) bytes: what the driver
/// reports, without needing a CUDA context.
pub(crate) fn memory(pci_bus_id: &str) -> Result<(u64, u64), String> {
    let n = load().ok_or_else(|| "NVML is not available (no NVIDIA driver library)".to_string())?;
    init(n)?;
    let pci =
        CString::new(pci_bus_id).map_err(|_| "the PCI bus id contained a NUL byte".to_string())?;
    let mut dev: Handle = std::ptr::null_mut();
    // SAFETY: nvmlDeviceGetHandleByPciBusId_v2 takes the NUL-terminated bus id
    // from the CString and fills in a device handle on success.
    let err = unsafe { (n.by_pci_bus_id)(pci.as_ptr(), &mut dev) };
    if err != 0 {
        return Err(error_string(n, err));
    }
    let mut mem = MemoryInfo {
        total: 0,
        free: 0,
        used: 0,
    };
    // SAFETY: `dev` is a live device handle from the call above; the struct is
    // zeroed, which NVML overwrites.
    let err = unsafe { (n.get_memory_info)(dev, &mut mem) };
    if err != 0 {
        return Err(error_string(n, err));
    }
    Ok((mem.free, mem.total))
}

/// NVML's name for an error code.
fn error_string(n: &Nvml, err: libc::c_int) -> String {
    // SAFETY: nvmlErrorString returns a NUL-terminated string that stays valid
    // for the process, for any error code; it is copied here.
    unsafe {
        let s = (n.error_string)(err);
        if s.is_null() {
            format!("NVML error {err}")
        } else {
            CStr::from_ptr(s).to_string_lossy().into_owned()
        }
    }
}
