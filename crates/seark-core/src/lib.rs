// SPDX-License-Identifier: MIT OR Apache-2.0
//! `seark-core` — Domain-neutral verified core (`#![forbid(unsafe_code)]`) for `seark`.
//!
//! Enforces proof obligations P1–P10 via Newtype Proof Witnesses, bounds-checked
//! slices, Q0.16 fixed-point arithmetic, and Kani bounded model-checking harnesses.

#![forbid(unsafe_code)]

pub mod bmw;
pub mod budget;
pub mod checked_slice;
pub mod compaction;
pub mod dense_scalar;
pub mod ed25519;
pub mod fusion;
pub mod hash;
pub mod ident_index;
pub mod json;
pub mod l0_memory;
pub mod l1_engine;
pub mod l2_aggregator;
pub mod mcp_session;
pub mod net_guard;
pub mod phonetic;
pub mod rabitq;
pub mod section_codec;
pub mod srk_format;
pub mod srk_writer;
pub mod tombstone;
pub mod worktree_lsm;
