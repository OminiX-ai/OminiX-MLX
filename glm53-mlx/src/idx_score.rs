//! GLM-5.3 Metal 4 NAX Lightning Indexer scorer backed by shared `ominix_ops::idx_score::SparseIdxScore`.

use mlx_rs::{error::Exception, Array};

pub struct IdxScoreKernel(ominix_ops::idx_score::SparseIdxScore);

impl IdxScoreKernel {
    pub fn new() -> Result<Self, Exception> {
        Ok(Self(ominix_ops::idx_score::SparseIdxScore::new()?))
    }

    pub fn scores(
        &self,
        q: &Array,
        w: &Array,
        keys: &Array,
        p0: i32,
    ) -> Result<Option<Array>, Exception> {
        self.0.scores(q, w, keys, p0, 1, 16, true)
    }
}
