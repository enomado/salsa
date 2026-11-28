//! No-op eviction policy - cache grows unbounded.
//!
//! This is the default eviction policy when no LRU capacity is specified.

use crate::Id;
use crate::function::eviction::{EvictionPolicy, Inline};

/// No eviction - cache grows unbounded.
pub struct NoopEviction;

impl EvictionPolicy for NoopEviction {
    /// Never evicted: inline, no extra allocation.
    type Slot<T: Send + Sync> = Inline<T>;

    fn new(_cap: usize) -> Self {
        Self
    }

    #[inline(always)]
    fn record_use(&self, _id: Id) {}

    #[inline(always)]
    fn for_each_evicted(&mut self, _cb: impl FnMut(Id)) {}
}
