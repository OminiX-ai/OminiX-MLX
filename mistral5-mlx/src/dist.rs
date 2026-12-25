//! Distributed JACCL (Thunderbolt 5 RDMA) / Ring (TCP) collective wrapper backed by `ominix-ops`.

use mlx_rs::{error::Exception, Array};

pub struct Group(ominix_ops::dist::Group);

impl Group {
    pub fn init(backend: &str) -> Result<Self, Exception> {
        Ok(Self(ominix_ops::dist::Group::init(backend)?))
    }

    pub fn init_if_distributed() -> Result<Option<Self>, Exception> {
        Ok(ominix_ops::dist::Group::init_if_distributed("MISTRAL5_DIST_BACKEND")?.map(Self))
    }

    pub fn rank(&self) -> i32 {
        self.0.rank()
    }

    pub fn size(&self) -> i32 {
        self.0.size()
    }

    pub fn all_sum(&self, x: &Array) -> Result<Array, Exception> {
        static FAKE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FAKE.get_or_init(|| {
            std::env::var("MISTRAL5_FAKE_SUM")
                .map(|v| v == "1")
                .unwrap_or(false)
        }) {
            return Ok(x.clone());
        }
        self.0.all_sum(x)
    }

    pub fn all_gather(&self, x: &Array) -> Result<Array, Exception> {
        self.0.all_gather(x)
    }
}

pub fn maybe_all_sum(group: Option<&Group>, x: Array) -> Result<Array, Exception> {
    match group {
        Some(g) if g.size() > 1 => g.all_sum(&x),
        _ => Ok(x),
    }
}

pub fn maybe_all_gather(group: Option<&Group>, x: Array) -> Result<Array, Exception> {
    match group {
        Some(g) if g.size() > 1 => g.all_gather(&x),
        _ => Ok(x),
    }
}
