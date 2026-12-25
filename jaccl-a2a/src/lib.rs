//! Native C++ dual-wire Thunderbolt 5 RDMA concurrent All-to-All & Broadcast
//! for Apple Silicon MLX JACCL clusters.
//!
//! Drives all `(world - 1) * n_wires` TB5 RDMA queue pairs simultaneously with
//! per-peer non-blocking `PIPELINE=2` double buffering, eliminating the 3-round
//! sequential XOR `send`/`recv` bottleneck in MLX 0.32.5 JACCL.

use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr;

#[repr(C)]
struct JacclA2AGroup {
    _opaque: [u8; 0],
}

extern "C" {
    fn jaccl_a2a_init(
        rank: c_int,
        ibv_devices_json_path: *const c_char,
        coordinator: *const c_char,
        port_offset: c_int,
    ) -> *mut JacclA2AGroup;
    fn jaccl_a2a_destroy(g: *mut JacclA2AGroup);
    fn jaccl_a2a_rank(g: *const JacclA2AGroup) -> c_int;
    fn jaccl_a2a_size(g: *const JacclA2AGroup) -> c_int;
    fn jaccl_a2a_all_to_all(
        g: *mut JacclA2AGroup,
        input: *const c_void,
        output: *mut c_void,
        chunk_bytes: usize,
    ) -> c_int;
    fn jaccl_a2a_broadcast(
        g: *mut JacclA2AGroup,
        data: *mut c_void,
        n_bytes: usize,
        root: c_int,
    ) -> c_int;
    fn jaccl_a2a_all_gather(
        g: *mut JacclA2AGroup,
        input: *const c_void,
        output: *mut c_void,
        chunk_bytes: usize,
    ) -> c_int;
    fn jaccl_a2a_send(
        g: *mut JacclA2AGroup,
        input: *const c_void,
        n_bytes: usize,
        dst: c_int,
    ) -> c_int;
    fn jaccl_a2a_recv(
        g: *mut JacclA2AGroup,
        output: *mut c_void,
        n_bytes: usize,
        src: c_int,
    ) -> c_int;
    fn jaccl_a2a_barrier(g: *mut JacclA2AGroup) -> c_int;
}

/// Safe handle to a native dual-wire full-mesh JACCL RDMA group.
pub struct JacclA2A {
    raw: *mut JacclA2AGroup,
    rank: usize,
    world: usize,
}

unsafe impl Send for JacclA2A {}
unsafe impl Sync for JacclA2A {}

impl JacclA2A {
    /// Initialize from `JACCL_RANK`/`MLX_RANK`, `JACCL_IBV_DEVICES`/`MLX_IBV_DEVICES`,
    /// and `JACCL_COORDINATOR`/`MLX_JACCL_COORDINATOR` (+ `port_offset`).
    ///
    /// Use `port_offset = 1` when coexisting with MLX's own JACCL group in the same process.
    pub fn from_env(port_offset: i32) -> Result<Self, String> {
        let raw = unsafe { jaccl_a2a_init(-1, ptr::null(), ptr::null(), port_offset) };
        if raw.is_null() {
            return Err("jaccl_a2a_init failed".to_string());
        }
        let rank = unsafe { jaccl_a2a_rank(raw) } as usize;
        let world = unsafe { jaccl_a2a_size(raw) } as usize;
        Ok(Self { raw, rank, world })
    }

    pub fn init(
        rank: i32,
        ibv_devices_json_path: &str,
        coordinator: &str,
        port_offset: i32,
    ) -> Result<Self, String> {
        let p = CString::new(ibv_devices_json_path).map_err(|e| e.to_string())?;
        let c = CString::new(coordinator).map_err(|e| e.to_string())?;
        let raw = unsafe { jaccl_a2a_init(rank, p.as_ptr(), c.as_ptr(), port_offset) };
        if raw.is_null() {
            return Err("jaccl_a2a_init failed".to_string());
        }
        let r = unsafe { jaccl_a2a_rank(raw) } as usize;
        let w = unsafe { jaccl_a2a_size(raw) } as usize;
        Ok(Self { raw, rank: r, world: w })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world(&self) -> usize {
        self.world
    }

    /// Concurrent dual-wire full-mesh All-to-All on raw byte buffers.
    ///
    /// # Safety
    /// `input` must be readable for `world * chunk_bytes` bytes, `output` must be writable
    /// for `world * chunk_bytes` bytes, and they must not overlap.
    pub unsafe fn all_to_all_raw(
        &self,
        input: *const u8,
        output: *mut u8,
        chunk_bytes: usize,
    ) -> Result<(), String> {
        let rc = jaccl_a2a_all_to_all(
            self.raw,
            input as *const c_void,
            output as *mut c_void,
            chunk_bytes,
        );
        if rc != 0 {
            return Err(format!("jaccl_a2a_all_to_all failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn all_to_all(&self, input: &[u8], output: &mut [u8]) -> Result<(), String> {
        let total = input.len();
        if output.len() != total {
            return Err(format!(
                "all_to_all buffer mismatch: in={} out={}",
                total,
                output.len()
            ));
        }
        if total % self.world != 0 {
            return Err(format!(
                "all_to_all size {} not divisible by world {}",
                total, self.world
            ));
        }
        let chunk = total / self.world;
        unsafe { self.all_to_all_raw(input.as_ptr(), output.as_mut_ptr(), chunk) }
    }

    /// Concurrent dual-wire multicast Broadcast from `root` to all ranks.
    pub fn broadcast(&self, data: &mut [u8], root: usize) -> Result<(), String> {
        let rc = unsafe {
            jaccl_a2a_broadcast(
                self.raw,
                data.as_mut_ptr() as *mut c_void,
                data.len(),
                root as c_int,
            )
        };
        if rc != 0 {
            return Err(format!("jaccl_a2a_broadcast failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn all_gather(&self, input: &[u8], output: &mut [u8]) -> Result<(), String> {
        if output.len() != input.len() * self.world {
            return Err("all_gather output size mismatch".to_string());
        }
        let rc = unsafe {
            jaccl_a2a_all_gather(
                self.raw,
                input.as_ptr() as *const c_void,
                output.as_mut_ptr() as *mut c_void,
                input.len(),
            )
        };
        if rc != 0 {
            return Err(format!("jaccl_a2a_all_gather failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn send(&self, input: &[u8], dst: usize) -> Result<(), String> {
        let rc = unsafe {
            jaccl_a2a_send(self.raw, input.as_ptr() as *const c_void, input.len(), dst as c_int)
        };
        if rc != 0 {
            return Err(format!("jaccl_a2a_send failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn recv(&self, output: &mut [u8], src: usize) -> Result<(), String> {
        let rc = unsafe {
            jaccl_a2a_recv(self.raw, output.as_mut_ptr() as *mut c_void, output.len(), src as c_int)
        };
        if rc != 0 {
            return Err(format!("jaccl_a2a_recv failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn barrier(&self) -> Result<(), String> {
        let rc = unsafe { jaccl_a2a_barrier(self.raw) };
        if rc != 0 {
            return Err(format!("jaccl_a2a_barrier failed (rc={rc})"));
        }
        Ok(())
    }
}

impl Drop for JacclA2A {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { jaccl_a2a_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}
