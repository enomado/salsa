#![cfg(all(feature = "inventory", feature = "salsa_unstable"))]
// Sizes below assume a 64-bit target.
#![cfg(target_pointer_width = "64")]

//! A query with an LRU keeps its value behind a box, so an evicted memo — a
//! "shell" that stays for its dependency edges — holds a pointer, not the
//! value's size. Inline, every shell kept `size_of::<Output>()` bytes of
//! nothing: on a large workspace that was ~0.2 GB of shells
//! (`ast_id_map` 88 B, `macro_arg` 88 B, `infer` 248 B, x 600 thousand).
//!
//! The oracle counts what the allocator actually gets back on eviction, not
//! what the accounting says, so a mutant that only reports small numbers
//! fails it too. One test in this binary: the counting allocator is global.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use salsa::Database as _;

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: forwards to `System`, only counting.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as isize - layout.size() as isize, Ordering::Relaxed);
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

#[salsa::input]
struct MyInput {
    #[returns(copy)]
    field: u64,
}

/// 512 bytes, none of them on the heap: whatever eviction gives back of it can
/// only be the value's own slot.
#[derive(Debug, PartialEq, Eq)]
struct Bulky([u64; 64]);

const CAPACITY: usize = 4;
const MEMOS: usize = 64;

#[salsa::tracked(returns(ref), lru = 4)]
fn bulky(db: &dyn salsa::Database, input: MyInput) -> Bulky {
    Bulky([input.field(db); 64])
}

#[test]
fn an_evicted_lru_memo_gives_its_value_back_to_the_allocator() {
    let value = std::mem::size_of::<Bulky>();
    assert_eq!(value, 512);

    let mut db = salsa::DatabaseImpl::new();
    let inputs: Vec<MyInput> = (0..MEMOS as u64).map(|i| MyInput::new(&db, i)).collect();
    for &input in &inputs {
        assert_eq!(bulky(&db, input).0[0], input.field(&db));
    }

    let before = LIVE.load(Ordering::Relaxed);
    db.trigger_lru_eviction();
    let released = before - LIVE.load(Ordering::Relaxed);

    // Every evicted value returns its 512 bytes; inline, eviction returned
    // nothing (`Bulky` owns no heap) — the bytes stayed in the shells.
    let evicted = (MEMOS - CAPACITY) * value;
    assert!(
        released >= evicted as isize,
        "eviction released {released} B, expected at least {evicted} B \
         ({} values of {value} B)",
        MEMOS - CAPACITY,
    );

    // The accounting agrees: a shell counts its pointer as the value's bytes,
    // a live memo the pointer and the box.
    let usage = <dyn salsa::Database>::memory_usage(&mut db);
    let info = &usage.queries["bulky"];
    assert_eq!(info.count(), MEMOS);
    assert_eq!(info.size_of_fields(), MEMOS * 8 + CAPACITY * value);

    // And an evicted memo still answers: recomputed, same value.
    for &input in &inputs {
        assert_eq!(bulky(&db, input).0, [input.field(&db); 64]);
    }
}
