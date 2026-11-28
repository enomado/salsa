//! Pluggable cache eviction strategies for memoized function values.
//!
//! This module provides the [`EvictionPolicy`] trait that allows different
//! eviction strategies to be used for salsa tracked functions.

mod lru;
mod noop;
#[cfg(feature = "salsa_unstable")]
mod sieve;

pub use lru::Lru;
pub use noop::NoopEviction;
#[cfg(feature = "salsa_unstable")]
pub use sieve::Sieve;

use crate::Id;

/// Trait for cache eviction strategies.
///
/// Implementations control when memoized values are evicted from the cache.
/// The eviction policy is selected at compile time via the `Configuration` trait.
pub trait EvictionPolicy: Send + Sync {
    /// Where a memo of this function keeps its value; see [`ValueSlot`].
    type Slot<T: Send + Sync>: ValueSlot<T>;

    /// Create a new eviction policy with the given capacity.
    fn new(capacity: usize) -> Self;

    /// Record that an item was accessed.
    fn record_use(&self, id: Id);

    /// Retune capacity through an erased ingredient. Policies without a runtime
    /// capacity keep the default and report that no change was applied.
    fn try_set_capacity(&mut self, _capacity: usize) -> bool {
        false
    }

    /// Whether this policy supports runtime capacity tuning.
    fn has_tunable_capacity(&self) -> bool {
        false
    }

    /// Iterate over items that should be evicted.
    ///
    /// Called once per revision during `reset_for_new_revision`.
    /// The callback `cb` should be invoked for each item to evict.
    fn for_each_evicted(&mut self, cb: impl FnMut(Id));
}

/// Where a memo keeps its value: inline in the memo, or behind a box.
///
/// Eviction drops the value but keeps the memo: its header and dependency
/// edges are what lets a dependent validate it without re-executing, so the
/// memo stays allocated as a "shell" until the key is recomputed or collected.
/// Kept inline, the value's slot is `size_of::<Output>()` bytes of nothing in
/// every shell — and a query with an LRU has far more shells than live values
/// (capacity 1024 against 660 thousand memos is a normal ratio). Behind a box
/// the slot is one pointer, and the value's bytes go away with the value.
///
/// So the policy picks the slot: one that evicts ([`Lru`]) boxes, one that
/// never does ([`NoopEviction`]) keeps the value inline and costs no extra
/// allocation.
pub trait ValueSlot<T>: Send + Sync {
    fn new(value: Option<T>) -> Self;

    fn get(&self) -> Option<&T>;

    /// Drops the value; the slot stays, empty.
    fn clear(&mut self);

    /// Bytes of the memo that count as the value's own, not as salsa's
    /// bookkeeping: the value's size for an inline slot, full or empty (the
    /// accounting salsa always had), the pointer for a boxed one.
    fn in_memo_bytes() -> usize;

    /// Bytes the value occupies outside the slot itself: the box of a boxed
    /// value, nothing for an inline or empty slot. Heap the value owns is not
    /// included — that is what `heap_size` measures.
    fn out_of_line_bytes(&self) -> usize;
}

/// The value inline in the memo.
#[derive(Debug)]
pub struct Inline<T>(Option<T>);

impl<T: Send + Sync> ValueSlot<T> for Inline<T> {
    #[inline(always)]
    fn new(value: Option<T>) -> Self {
        Self(value)
    }

    #[inline(always)]
    fn get(&self) -> Option<&T> {
        self.0.as_ref()
    }

    fn clear(&mut self) {
        self.0 = None;
    }

    fn in_memo_bytes() -> usize {
        std::mem::size_of::<T>()
    }

    fn out_of_line_bytes(&self) -> usize {
        0
    }
}

/// The value in a box of its own, so that an evicted memo keeps a null
/// pointer, not the value's size.
#[derive(Debug)]
pub struct Boxed<T>(Option<Box<T>>);

impl<T: Send + Sync> ValueSlot<T> for Boxed<T> {
    #[inline(always)]
    fn new(value: Option<T>) -> Self {
        Self(value.map(Box::new))
    }

    #[inline(always)]
    fn get(&self) -> Option<&T> {
        self.0.as_deref()
    }

    fn clear(&mut self) {
        self.0 = None;
    }

    fn in_memo_bytes() -> usize {
        std::mem::size_of::<Self>()
    }

    fn out_of_line_bytes(&self) -> usize {
        self.0.as_ref().map_or(0, |_| std::mem::size_of::<T>())
    }
}

/// An eviction policy whose capacity can be changed at runtime.
pub trait HasCapacity: EvictionPolicy {
    /// Sets the maximum capacity. Zero disables eviction.
    fn set_capacity(&mut self, capacity: usize);
}
