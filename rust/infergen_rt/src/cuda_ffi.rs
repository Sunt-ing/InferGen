use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::OnceLock;

const RTLD_LAZY: c_int = 0x0001;
const RTLD_NOLOAD: c_int = 0x0004;
const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;

type CudaMemcpyAsyncFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int;
type CudaStreamSyncFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaEventCreateWithFlagsFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
type CudaEventDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type CudaEventSyncFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaGetDeviceFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CudaSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type CudaGraphLaunchFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type CudaGetErrorStringFn = unsafe extern "C" fn(c_int) -> *const c_char;

struct CudaApi {
    memcpy_async: CudaMemcpyAsyncFn,
    stream_sync: CudaStreamSyncFn,
    event_create: CudaEventCreateWithFlagsFn,
    event_destroy: CudaEventDestroyFn,
    event_record: CudaEventRecordFn,
    event_sync: CudaEventSyncFn,
    get_device: CudaGetDeviceFn,
    set_device: CudaSetDeviceFn,
    graph_launch: Option<CudaGraphLaunchFn>,
    get_error_string: Option<CudaGetErrorStringFn>,
}

static CUDA_API: OnceLock<CudaApi> = OnceLock::new();

unsafe fn lookup_symbol(handle: *mut c_void, name: &str) -> *mut c_void {
    CString::new(name).map_or(std::ptr::null_mut(), |c| dlsym(handle, c.as_ptr()))
}

unsafe fn try_resolve_handle(handle: *mut c_void) -> Option<CudaApi> {
    let p_memcpy = lookup_symbol(handle, "cudaMemcpyAsync");
    let p_sync = lookup_symbol(handle, "cudaStreamSynchronize");
    let p_ev_create = lookup_symbol(handle, "cudaEventCreateWithFlags");
    let p_ev_destroy = lookup_symbol(handle, "cudaEventDestroy");
    let p_ev_record = lookup_symbol(handle, "cudaEventRecord");
    let p_ev_sync = lookup_symbol(handle, "cudaEventSynchronize");
    let p_get_dev = lookup_symbol(handle, "cudaGetDevice");
    let p_set_dev = lookup_symbol(handle, "cudaSetDevice");
    if p_memcpy.is_null()
        || p_sync.is_null()
        || p_ev_create.is_null()
        || p_ev_destroy.is_null()
        || p_ev_record.is_null()
        || p_ev_sync.is_null()
        || p_get_dev.is_null()
        || p_set_dev.is_null()
    {
        return None;
    }
    let p_launch = lookup_symbol(handle, "cudaGraphLaunch");
    let p_err = lookup_symbol(handle, "cudaGetErrorString");
    Some(CudaApi {
        memcpy_async: std::mem::transmute(p_memcpy),
        stream_sync: std::mem::transmute(p_sync),
        event_create: std::mem::transmute(p_ev_create),
        event_destroy: std::mem::transmute(p_ev_destroy),
        event_record: std::mem::transmute(p_ev_record),
        event_sync: std::mem::transmute(p_ev_sync),
        get_device: std::mem::transmute(p_get_dev),
        set_device: std::mem::transmute(p_set_dev),
        graph_launch: (!p_launch.is_null()).then(|| std::mem::transmute(p_launch)),
        get_error_string: (!p_err.is_null()).then(|| std::mem::transmute(p_err)),
    })
}

fn load_cuda_api() -> Option<CudaApi> {
    if let Some(api) = unsafe { try_resolve_handle(RTLD_DEFAULT) } {
        return Some(api);
    }
    for lib in ["libtorch_cuda.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so"] {
        let Ok(clib) = CString::new(lib) else { continue };
        let handle = unsafe { dlopen(clib.as_ptr(), RTLD_LAZY | RTLD_NOLOAD) };
        if !handle.is_null() {
            if let Some(api) = unsafe { try_resolve_handle(handle) } {
                return Some(api);
            }
        }
    }
    None
}

fn get_cuda_api() -> Option<&'static CudaApi> {
    if let Some(a) = CUDA_API.get() {
        return Some(a);
    }
    let loaded = load_cuda_api()?;
    let _ = CUDA_API.set(loaded);
    CUDA_API.get()
}

fn api() -> Result<&'static CudaApi, String> {
    get_cuda_api().ok_or_else(|| "CUDA runtime library (libcudart) is not loaded in this process".to_string())
}

fn format_cuda_error(a: &CudaApi, op: &str, code: c_int) -> String {
    if let Some(err_fn) = a.get_error_string {
        let ptr = unsafe { err_fn(code) };
        if !ptr.is_null() {
            if let Ok(msg) = unsafe { CStr::from_ptr(ptr) }.to_str() {
                return format!("{op} failed with CUDA error {code}: {msg}");
            }
        }
    }
    format!("{op} failed with CUDA error {code}")
}

pub fn cuda_available() -> bool {
    get_cuda_api().is_some()
}

pub fn cuda_graph_ffi_available() -> bool {
    get_cuda_api().map(|a| a.graph_launch.is_some()).unwrap_or(false)
}

pub struct DeviceGuard {
    prev_device: Option<c_int>,
}

impl DeviceGuard {
    #[inline]
    pub fn new(device_index: i32) -> Result<Self, String> {
        if device_index < 0 {
            return Ok(Self { prev_device: None });
        }
        let a = api()?;
        let mut cur: c_int = 0;
        let rc = unsafe { (a.get_device)(&mut cur) };
        if rc != 0 {
            return Err(format_cuda_error(a, "cudaGetDevice", rc));
        }
        if cur == device_index as c_int {
            return Ok(Self { prev_device: None });
        }
        let rc = unsafe { (a.set_device)(device_index as c_int) };
        if rc != 0 {
            return Err(format_cuda_error(a, "cudaSetDevice", rc));
        }
        Ok(Self { prev_device: Some(cur) })
    }
}

impl Drop for DeviceGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(prev) = self.prev_device {
            if let Ok(a) = api() {
                let _ = unsafe { (a.set_device)(prev) };
            }
        }
    }
}

#[inline]
fn memcpy_async(dst: usize, src: usize, nbytes: usize, kind: c_int, stream: usize, label: &str) -> Result<(), String> {
    if nbytes == 0 {
        return Ok(());
    }
    let a = api()?;
    let rc = unsafe { (a.memcpy_async)(dst as *mut c_void, src as *const c_void, nbytes, kind, stream as *mut c_void) };
    if rc != 0 {
        return Err(format_cuda_error(a, label, rc));
    }
    Ok(())
}

#[inline]
pub fn memcpy_h2d_async(dst_dev: usize, src_host: usize, nbytes: usize, stream: usize) -> Result<(), String> {
    memcpy_async(dst_dev, src_host, nbytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream, "cudaMemcpyAsync(H2D)")
}

#[inline]
pub fn memcpy_d2h_async(dst_host: usize, src_dev: usize, nbytes: usize, stream: usize) -> Result<(), String> {
    memcpy_async(dst_host, src_dev, nbytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream, "cudaMemcpyAsync(D2H)")
}

#[inline]
pub fn memcpy_d2d_async(dst_dev: usize, src_dev: usize, nbytes: usize, stream: usize) -> Result<(), String> {
    memcpy_async(dst_dev, src_dev, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream, "cudaMemcpyAsync(D2D)")
}

#[inline]
pub fn stream_synchronize(stream: usize) -> Result<(), String> {
    let a = api()?;
    let rc = unsafe { (a.stream_sync)(stream as *mut c_void) };
    if rc != 0 {
        return Err(format_cuda_error(a, "cudaStreamSynchronize", rc));
    }
    Ok(())
}

pub fn event_create_no_timing() -> Result<usize, String> {
    let a = api()?;
    let mut ev: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { (a.event_create)(&mut ev, CUDA_EVENT_DISABLE_TIMING) };
    if rc != 0 {
        return Err(format_cuda_error(a, "cudaEventCreateWithFlags", rc));
    }
    Ok(ev as usize)
}

pub fn event_destroy(event: usize) {
    if event != 0 {
        if let Ok(a) = api() {
            let _ = unsafe { (a.event_destroy)(event as *mut c_void) };
        }
    }
}

#[inline]
pub fn event_record(event: usize, stream: usize) -> Result<(), String> {
    if event == 0 {
        return Err("null cudaEvent_t handle".to_string());
    }
    let a = api()?;
    let rc = unsafe { (a.event_record)(event as *mut c_void, stream as *mut c_void) };
    if rc != 0 {
        return Err(format_cuda_error(a, "cudaEventRecord", rc));
    }
    Ok(())
}

#[inline]
pub fn event_synchronize(event: usize) -> Result<(), String> {
    if event == 0 {
        return Err("null cudaEvent_t handle".to_string());
    }
    let a = api()?;
    let rc = unsafe { (a.event_sync)(event as *mut c_void) };
    if rc != 0 {
        return Err(format_cuda_error(a, "cudaEventSynchronize", rc));
    }
    Ok(())
}

#[inline]
pub fn graph_launch(graph_exec: usize, stream: usize) -> Result<(), String> {
    if graph_exec == 0 {
        return Err("null cudaGraphExec_t handle".to_string());
    }
    let a = api()?;
    let launch_fn = a.graph_launch.ok_or_else(|| "cudaGraphLaunch symbol unavailable".to_string())?;
    let rc = unsafe { launch_fn(graph_exec as *mut c_void, stream as *mut c_void) };
    if rc != 0 {
        return Err(format_cuda_error(a, "cudaGraphLaunch", rc));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_byte_noop_and_null_graph_rejected() {
        assert!(memcpy_h2d_async(0, 0, 0, 0).is_ok());
        assert!(memcpy_d2h_async(0, 0, 0, 0).is_ok());
        assert!(memcpy_d2d_async(0, 0, 0, 0).is_ok());
        assert!(graph_launch(0, 0).is_err());
    }
}
