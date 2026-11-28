#![cfg(all(feature = "inventory", feature = "salsa_unstable"))]

//! `Database::set_forget_evicted_memos_by_name`: LRU eviction drops the whole
//! memo — value, header and dependency edges — instead of leaving a shell.
//!
//! A shell exists so that a dependent can validate the evicted memo by its
//! edges without re-executing anything. The price is the edges: on a large
//! workspace, type inference of every body leaves ~80 thousand shells of
//! ~2.4 KB each, almost all of it edges, against a few hundred live dependents.
//! Forgetting trades that memory for re-executing those dependents.
//!
//! The tests pin both sides of the trade on one tiny graph, plus the memos that
//! must never be forgotten.

mod common;
use common::{LogDatabase, LoggerDatabase};

use expect_test::expect;
use salsa::{Database as _, Setter};

#[salsa::input]
struct MyInput {
    #[returns(copy)]
    field: u32,
}

/// An input nobody reads: writing it only opens a new revision.
#[salsa::input]
struct Unrelated {
    #[returns(copy)]
    v: u32,
}

#[salsa::tracked(returns(copy), lru = 1)]
fn inner(db: &dyn LogDatabase, input: MyInput) -> u32 {
    db.push_log(format!("inner({})", input.field(db)));
    input.field(db) * 2
}

/// The dependent: no LRU, so its value lives and it validates `inner` by edges.
#[salsa::tracked(returns(copy))]
fn outer(db: &dyn LogDatabase, input: MyInput) -> u32 {
    db.push_log(format!("outer({})", input.field(db)));
    inner(db, input) + 1
}

#[salsa::tracked]
struct Made<'db> {
    #[returns(copy)]
    v: u32,
}

/// Creates a tracked struct, i.e. owns an output: its memo must stay.
#[salsa::tracked(returns(copy), lru = 1)]
fn makes(db: &dyn LogDatabase, input: MyInput) -> u32 {
    Made::new(db, input.field(db)).v(db)
}

const INNER: &str = "inner";
const MAKES: &str = "makes";

fn memo_count(db: &mut LoggerDatabase, query: &str) -> usize {
    let usage = <dyn salsa::Database>::memory_usage(db);
    usage.queries.get(query).map_or(0, |info| info.count())
}

/// `outer(a)` and then `inner(b)`, so that eviction at capacity 1 takes `inner(a)`.
fn evict_inner_of_a(forget: bool) -> (LoggerDatabase, MyInput, Unrelated) {
    let mut db = LoggerDatabase::default();
    if forget {
        assert_eq!(db.set_forget_evicted_memos_by_name(INNER, true), 1);
    }
    let a = MyInput::new(&db, 1);
    let b = MyInput::new(&db, 2);
    let unrelated = Unrelated::new(&db, 0);
    assert_eq!(outer(&db, a), 3);
    assert_eq!(inner(&db, b), 4);
    db.clear_logs();

    // A new revision: eviction runs, the key of `a` is the least recent.
    unrelated.set_v(&mut db).to(1);
    (db, a, unrelated)
}

#[test]
fn a_shell_lets_the_dependent_validate_without_executing() {
    let (mut db, a, _) = evict_inner_of_a(false);
    assert_eq!(
        memo_count(&mut db, INNER),
        2,
        "the evicted memo stays as a shell"
    );

    assert_eq!(outer(&db, a), 3);
    db.assert_logs(expect!["[]"]);
}

#[test]
fn a_forgotten_memo_frees_its_slot_and_its_dependent_re_executes() {
    let (mut db, a, _) = evict_inner_of_a(true);
    assert_eq!(memo_count(&mut db, INNER), 1, "only the live memo is left");

    // `outer` cannot validate a memo that is gone: it re-executes, and so does
    // `inner`. Same answer.
    assert_eq!(outer(&db, a), 3);
    db.assert_logs(expect![[r#"
        [
            "outer(1)",
            "inner(1)",
        ]"#]]);

    // And it is still incremental afterwards: a real change is seen.
    a.set_field(&mut db).to(5);
    assert_eq!(outer(&db, a), 11);
}

#[test]
fn forgetting_is_per_query_and_can_be_switched_back() {
    let mut db = LoggerDatabase::default();
    assert_eq!(
        db.set_forget_evicted_memos_by_name("no such query", true),
        0
    );
    assert_eq!(
        db.set_forget_evicted_memos_by_name("outer", true),
        0,
        "no LRU"
    );
    assert_eq!(db.set_forget_evicted_memos_by_name(INNER, true), 1);
    assert_eq!(db.set_forget_evicted_memos_by_name(INNER, false), 1);

    let a = MyInput::new(&db, 1);
    let b = MyInput::new(&db, 2);
    inner(&db, a);
    inner(&db, b);
    db.trigger_lru_eviction();
    assert_eq!(memo_count(&mut db, INNER), 2, "switched off again: a shell");
}

#[test]
fn a_memo_that_owns_an_output_is_only_emptied() {
    let mut db = LoggerDatabase::default();
    assert_eq!(db.set_forget_evicted_memos_by_name(MAKES, true), 1);
    let a = MyInput::new(&db, 1);
    let b = MyInput::new(&db, 2);
    assert_eq!(makes(&db, a), 1);
    assert_eq!(makes(&db, b), 2);
    db.trigger_lru_eviction();

    // Re-execution diffs outputs against the old memo; without it the tracked
    // struct would be orphaned. So the memo stays, as a shell.
    assert_eq!(memo_count(&mut db, MAKES), 2);
    assert_eq!(makes(&db, a), 1);
}

#[test]
fn a_forgotten_inline_memo_can_be_reinserted() {
    let mut db = LoggerDatabase::default();
    assert_eq!(db.set_forget_evicted_memos_by_name(INNER, true), 1);
    let a = MyInput::new(&db, 1);
    let b = MyInput::new(&db, 2);
    // Only `inner` runs on these keys: their memo tables never become arrays.
    assert_eq!(inner(&db, a), 2);
    assert_eq!(inner(&db, b), 4);
    db.assert_logs_len(2);
    db.trigger_lru_eviction();
    assert_eq!(memo_count(&mut db, INNER), 1);
    assert_eq!(inner(&db, a), 2);
    db.assert_logs_len(1);
    assert_eq!(inner(&db, a), 2);
    db.assert_logs_len(0);
}
