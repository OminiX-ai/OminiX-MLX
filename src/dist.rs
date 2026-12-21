//! Thunderbolt 5 RDMA distributed collectives over MLX JACCL.
//!
//! Exposes full-mesh dual-wire `all_sum`, `all_gather`, `sum_scatter`, `send`, `recv`,
//! `recv_like`, barrier, and Ulysses XOR-round `all_to_all`.

use std::ffi::CString;

use mlx_rs::{
    error::Exception,
    ops::{concatenate_axis, indexing::IndexOp},
    Array, Dtype, Stream,
};

pub struct Group {
    raw: mlx_sys::mlx_distributed_group,
}

unsafe impl Send for Group {}
unsafe impl Sync for Group {}

impl Group {
    pub fn init(backend: &str) -> Result<Self, Exception> {
        let name = CString::new(backend).expect("backend has no NUL");
        let raw = unsafe { mlx_sys::mlx_distributed_init_backend(true, name.as_ptr()) };
        if raw.ctx.is_null() {
            return Err(Exception::custom(format!("could not join the {backend} group")));
        }
        Ok(Self { raw })
    }

    pub fn rank(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_rank(self.raw) }
    }

    pub fn size(&self) -> i32 {
        unsafe { mlx_sys::mlx_distributed_group_size(self.raw) }
    }

    /// Element-wise sum across all ranks.
    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_sum(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("mlx_distributed_all_sum failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    /// Gather `x` [n, ...] from every rank along axis 0 -> [size * n, ...].
    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_all_gather(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("mlx_distributed_all_gather failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    /// Reduce-scatter `x` [size * n, ...] along axis 0 -> [n, ...] per rank (summed over ranks).
    pub fn sum_scatter(&self, x: &Array) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_sum_scatter(&mut res, x.as_ptr(), self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom("mlx_distributed_sum_scatter failed"));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn send_on(&self, x: &Array, dst: i32, stream: &Stream) -> Result<Array, Exception> {
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_send(&mut res, x.as_ptr(), dst, self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom(format!("mlx_distributed_send to {dst} failed")));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn send(&self, x: &Array, dst: i32) -> Result<Array, Exception> {
        self.send_on(x, dst, &Stream::cpu())
    }

    pub fn recv_like_on(&self, like: &Array, src: i32, stream: &Stream) -> Result<Array, Exception> {
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_recv_like(&mut res, like.as_ptr(), src, self.raw, stream.as_ptr());
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom(format!("mlx_distributed_recv_like from {src} failed")));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn recv_like(&self, like: &Array, src: i32) -> Result<Array, Exception> {
        self.recv_like_on(like, src, &Stream::cpu())
    }

    pub fn recv(&self, shape: &[i32], dtype: Dtype, src: i32) -> Result<Array, Exception> {
        let stream = Stream::cpu();
        unsafe {
            let mut res = mlx_sys::mlx_array_new();
            let status = mlx_sys::mlx_distributed_recv(
                &mut res,
                shape.as_ptr(),
                shape.len(),
                dtype.into(),
                src,
                self.raw,
                stream.as_ptr(),
            );
            if status != 0 {
                mlx_sys::mlx_array_free(res);
                return Err(Exception::custom(format!("mlx_distributed_recv from {src} failed")));
            }
            Ok(Array::from_ptr(res))
        }
    }

    pub fn barrier(&self) -> Result<(), Exception> {
        let zero = Array::from_slice(&[0i32], &[1]);
        let s = self.all_sum(&zero)?;
        s.eval()?;
        Ok(())
    }

    /// All-to-all over axis 0 for power-of-two world sizes (2 or 4):
    /// `input` has shape `[world, ...]`. Returns `[world, ...]` where output slice `p`
    /// came from rank `p`'s input slice `self.rank()`.
    ///
    /// Uses deadlock-free XOR pair scheduling (`peer = rank ^ step`) with lower-rank-sends-first
    /// ordering on each round so both peers complete cleanly over JACCL dual-wire RDMA.
    pub fn all_to_all(&self, input: &Array) -> Result<Array, Exception> {
        let world = self.size() as usize;
        let rank = self.rank() as usize;
        if world == 1 {
            return Ok(input.clone());
        }
        assert!(
            world.is_power_of_two(),
            "all_to_all requires power-of-two world size, got {world}"
        );

        // Deadlock-free XOR pair scheduling across JACCL dual-wire RDMA.
        // Note: MLX 0.32.5 JACCL deadlocks on multi-stream send/recv inside a single eval,
        // so sequential XOR rounds are the verified safe path.
        let mut parts: Vec<Option<Array>> = vec![None; world];
        parts[rank] = Some(input.index(rank as i32));
        for step in 1..world {
            let peer = rank ^ step;
            let tx = input.index(peer as i32).contiguous()?;
            tx.eval()?;
            if rank < peer {
                let tok = self.send(&tx, peer as i32)?;
                tok.eval()?;
                let rx = self.recv_like(&tx, peer as i32)?;
                rx.eval()?;
                parts[peer] = Some(rx);
            } else {
                let rx = self.recv_like(&tx, peer as i32)?;
                rx.eval()?;
                let tok = self.send(&tx, peer as i32)?;
                tok.eval()?;
                parts[peer] = Some(rx);
            }
        }
        let unwrapped: Vec<Array> = parts.into_iter().map(|p| p.unwrap()).collect();

        let expanded: Vec<Array> = unwrapped
            .iter()
            .map(|a| {
                let mut sh = Vec::with_capacity(a.ndim() + 1);
                sh.push(1);
                sh.extend_from_slice(a.shape());
                a.reshape(&sh)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let exp_refs: Vec<&Array> = expanded.iter().collect();
        concatenate_axis(&exp_refs, 0)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        unsafe { mlx_sys::mlx_distributed_group_free(self.raw) };
    }
}

/// Optional cluster group — runs identically on 1 Mac (`None`) or N Macs (`Some(Group)`).
pub struct Dist {
    group: Option<Group>,
}

impl Dist {
    pub fn single() -> Self {
        Self { group: None }
    }

    pub fn from_env() -> Result<Self, Exception> {
        if std::env::var("MLX_RANK").is_ok() || std::env::var("JACCL_RANK").is_ok() {
            let backend = std::env::var("H3_DIST_BACKEND").unwrap_or_else(|_| "jaccl".to_string());
            Ok(Self { group: Some(Group::init(&backend)?) })
        } else {
            Ok(Self::single())
        }
    }

    pub fn rank(&self) -> usize {
        self.group.as_ref().map(|g| g.rank() as usize).unwrap_or(0)
    }

    pub fn world(&self) -> usize {
        self.group.as_ref().map(|g| g.size() as usize).unwrap_or(1)
    }

    pub fn is_distributed(&self) -> bool {
        self.world() > 1
    }

    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        match &self.group {
            Some(g) => g.all_sum(x),
            None => Ok(x.clone()),
        }
    }

    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        match &self.group {
            Some(g) => g.all_gather(x),
            None => Ok(x.clone()),
        }
    }

    pub fn sum_scatter(&self, x: &Array) -> Result<Array, Exception> {
        match &self.group {
            Some(g) => g.sum_scatter(x),
            None => Ok(x.clone()),
        }
    }

    pub fn all_to_all(&self, x: &Array) -> Result<Array, Exception> {
        match &self.group {
            Some(g) => g.all_to_all(x),
            None => Ok(x.clone()),
        }
    }

    pub fn send(&self, x: &Array, dst: i32) -> Result<Array, Exception> {
        match &self.group {
            Some(g) => g.send(x, dst),
            None => Ok(x.clone()),
        }
    }

    pub fn recv(&self, shape: &[i32], dtype: Dtype, src: i32) -> Result<Array, Exception> {
        match &self.group {
            Some(g) => g.recv(shape, dtype, src),
            None => Err(Exception::custom("recv called in single-rank mode")),
        }
    }

    pub fn barrier(&self) -> Result<(), Exception> {
        if let Some(g) = &self.group {
            g.barrier()?;
        }
        Ok(())
    }

    /// Broadcast a contiguous array of known `shape` and `dtype` from rank 0 to all other ranks over JACCL RDMA.
    pub fn broadcast_from_rank0(
        &self,
        x_opt: Option<&Array>,
        shape: &[i32],
        dtype: Dtype,
    ) -> Result<Array, Exception> {
        let Some(g) = &self.group else {
            return Ok(x_opt.expect("rank 0 array required").clone());
        };
        let w = g.size();
        if w <= 1 {
            return Ok(x_opt.expect("rank 0 array required").clone());
        }
        if g.rank() == 0 {
            let x = x_opt.expect("rank 0 array required").as_dtype(dtype)?.contiguous()?;
            x.eval()?;
            for dst in 1..w {
                let tok = g.send(&x, dst)?;
                tok.eval()?;
            }
            Ok(x)
        } else {
            let rx = g.recv(shape, dtype, 0)?;
            rx.eval()?;
            Ok(rx)
        }
    }
}
