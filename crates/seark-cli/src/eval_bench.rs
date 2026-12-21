// SPDX-License-Identifier: MIT OR Apache-2.0
//! Self-contained evaluation & competitor benchmark harness for `seark` retrieval quality
//! (`Hit@1`, `Hit@3`, `Hit@5`, `MRR@10`, `NDCG@10`), query latency (`p50`, `p95`, `p99`),
//! exact `f64` Single-Field Okapi BM25 (`k1 = 1.2, b = 0.75`) reference comparison, and
//! deterministic 50k / 400k multilingual EN/JA/Code scale benchmarks.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

/// Single labeled benchmark query mapping a query string to an expected URL/path substring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalQuery {
    pub query: &'static str,
    pub expected_url_substr: &'static str,
    pub is_identifier: bool,
}

/// Aggregated ranking quality and latency metrics over a benchmark query suite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalMetrics {
    pub total_queries: usize,
    pub hit_at_1: f64,
    pub hit_at_3: f64,
    pub hit_at_5: f64,
    pub mrr_at_10: f64,
    pub ndcg_at_10: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

/// Canonical suite of 28 Rust standard library evaluation queries (14 identifier + 14 conceptual).
pub fn canonical_rust_stdlib_queries() -> Vec<EvalQuery> {
    vec![
        EvalQuery {
            query: "std::vec::Vec::push",
            expected_url_substr: "struct.Vec.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "HashMap::entry",
            expected_url_substr: "struct.HashMap.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Ipv4Addr::to_ipv6_mapped",
            expected_url_substr: "struct.Ipv4Addr.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Slice::binary_search_by_key",
            expected_url_substr: "primitive.slice.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Arc::downgrade",
            expected_url_substr: "struct.Arc.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Result::ok_or_else",
            expected_url_substr: "enum.Result.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "BTreeMap::range",
            expected_url_substr: "struct.BTreeMap.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Pin::as_mut",
            expected_url_substr: "struct.Pin.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Mutex::lock",
            expected_url_substr: "struct.Mutex.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "RefCell::borrow_mut",
            expected_url_substr: "struct.RefCell.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Duration::from_secs",
            expected_url_substr: "struct.Duration.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "PathBuf::join",
            expected_url_substr: "struct.PathBuf.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "TcpStream::connect",
            expected_url_substr: "struct.TcpStream.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "Iterator::filter_map",
            expected_url_substr: "trait.Iterator.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "append element to dynamic array vector",
            expected_url_substr: "struct.Vec.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "atomic reference counted shared pointer",
            expected_url_substr: "struct.Arc.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "read file into byte vector",
            expected_url_substr: "fn.read.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "utf8 string slice byte length",
            expected_url_substr: "primitive.str.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "channel multi producer single consumer",
            expected_url_substr: "fn.channel.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "memory mapped file descriptor raw fd",
            expected_url_substr: "trait.AsRawFd.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "mutual exclusion lock poisoned mutex",
            expected_url_substr: "struct.Mutex.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "hash map key value lookup insert",
            expected_url_substr: "struct.HashMap.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "ordered map sorted range query",
            expected_url_substr: "struct.BTreeMap.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "doubly ended queue ring buffer",
            expected_url_substr: "struct.VecDeque.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "priority queue binary heap max element",
            expected_url_substr: "struct.BinaryHeap.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "nullable optional value some none",
            expected_url_substr: "enum.Option.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "error handling recoverable result ok err",
            expected_url_substr: "enum.Result.html",
            is_identifier: false,
        },
        EvalQuery {
            query: "interior mutability runtime borrow checking",
            expected_url_substr: "struct.RefCell.html",
            is_identifier: false,
        },
    ]
}

/// Extended 40-query multilingual Rust stdlib suite (28 English identifier/conceptual +
/// 12 space-free Japanese Katakana cross-script queries targeting English documentation).
pub fn multilingual_rust_stdlib_queries() -> Vec<EvalQuery> {
    let mut suite = canonical_rust_stdlib_queries();
    suite.extend_from_slice(&[
        EvalQuery {
            query: "ハッシュマップのエントリ",
            expected_url_substr: "struct.HashMap.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "ビーツリーマップのレンジ",
            expected_url_substr: "struct.BTreeMap.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "ベクタのリテイン",
            expected_url_substr: "struct.Vec.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "ミューテックスのポイズン",
            expected_url_substr: "struct.Mutex.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "アトミックのダウングレード",
            expected_url_substr: "struct.Arc.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "バイナリヒープのピーク",
            expected_url_substr: "struct.BinaryHeap.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "デュレーションのミリ",
            expected_url_substr: "struct.Duration.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "スライスのバイナリサーチ",
            expected_url_substr: "primitive.slice.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "イテレータのフィルタマップ",
            expected_url_substr: "trait.Iterator.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "リザルトとエラー",
            expected_url_substr: "enum.Result.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "オプションのサム",
            expected_url_substr: "enum.Option.html",
            is_identifier: true,
        },
        EvalQuery {
            query: "ストリングのスライスとバイト",
            expected_url_substr: "primitive.str.html",
            is_identifier: true,
        },
    ]);
    suite
}

/// Evaluates `search_fn` over `queries`, returning `Hit@1`, `Hit@3`, `Hit@5`,
/// `MRR@10`, `NDCG@10`, and `p50`/`p95`/`p99` query latencies in microseconds and milliseconds.
pub fn compute_eval_metrics<F>(queries: &[EvalQuery], mut search_fn: F) -> EvalMetrics
where
    F: FnMut(&str) -> Vec<String>,
{
    if queries.is_empty() {
        return EvalMetrics {
            total_queries: 0,
            hit_at_1: 0.0,
            hit_at_3: 0.0,
            hit_at_5: 0.0,
            mrr_at_10: 0.0,
            ndcg_at_10: 0.0,
            p50_us: 0,
            p95_us: 0,
            p99_us: 0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
        };
    }

    let mut hit1 = 0usize;
    let mut hit3 = 0usize;
    let mut hit5 = 0usize;
    let mut mrr_sum = 0.0f64;
    let mut ndcg_sum = 0.0f64;
    let mut latencies_us = Vec::with_capacity(queries.len());

    for q in queries {
        let start = Instant::now();
        let results = search_fn(q.query);
        let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        latencies_us.push(elapsed_us);

        let rank = results
            .iter()
            .take(10)
            .position(|url| url.contains(q.expected_url_substr))
            .map(|idx| idx + 1);

        if let Some(r) = rank {
            if r <= 1 {
                hit1 += 1;
            }
            if r <= 3 {
                hit3 += 1;
            }
            if r <= 5 {
                hit5 += 1;
            }
            mrr_sum += 1.0 / (r as f64);
            ndcg_sum += 1.0 / ((r + 1) as f64).log2();
        }
    }

    latencies_us.sort_unstable();
    let n = queries.len() as f64;
    let p50_us = percentile_us(&latencies_us, 0.50);
    let p95_us = percentile_us(&latencies_us, 0.95);
    let p99_us = percentile_us(&latencies_us, 0.99);

    EvalMetrics {
        total_queries: queries.len(),
        hit_at_1: (hit1 as f64) / n,
        hit_at_3: (hit3 as f64) / n,
        hit_at_5: (hit5 as f64) / n,
        mrr_at_10: mrr_sum / n,
        ndcg_at_10: ndcg_sum / n,
        p50_us,
        p95_us,
        p99_us,
        p50_ms: (p50_us as f64) / 1000.0,
        p95_ms: (p95_us as f64) / 1000.0,
        p99_ms: (p99_us as f64) / 1000.0,
    }
}

/// Computes the nearest-rank percentile (`pct` in `0.0..=1.0`) on a pre-sorted slice.
pub fn percentile_us(sorted_us: &[u64], pct: f64) -> u64 {
    if sorted_us.is_empty() {
        return 0;
    }
    let clamped = pct.clamp(0.0, 1.0);
    let max_idx = sorted_us.len() - 1;
    let rank_idx = ((clamped * (max_idx as f64)).round() as usize).min(max_idx);
    sorted_us[rank_idx]
}

/// Formats an [`EvalMetrics`] report as a compact human-readable summary.
pub fn format_metrics_report(metrics: &EvalMetrics) -> String {
    format!(
        "queries={} Hit@1={:.3} Hit@3={:.3} Hit@5={:.3} MRR@10={:.3} NDCG@10={:.3} p50={}us ({:.3}ms) p95={}us ({:.3}ms) p99={}us ({:.3}ms)",
        metrics.total_queries,
        metrics.hit_at_1,
        metrics.hit_at_3,
        metrics.hit_at_5,
        metrics.mrr_at_10,
        metrics.ndcg_at_10,
        metrics.p50_us,
        metrics.p50_ms,
        metrics.p95_us,
        metrics.p95_ms,
        metrics.p99_us,
        metrics.p99_ms,
    )
}

// ============================================================================
// Exact Reference Single-Field Okapi BM25 (`k1 = 1.2, b = 0.75`) Baseline
// ============================================================================

/// Standard Unicode alphanumeric lowercased word tokenizer (matching out-of-the-box
/// single-field Tantivy / Lucene `SimpleTokenizer`).
pub fn tokenize_standard_bm25_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur.chars().count() >= 2 {
        out.push(cur);
    }
    out
}

/// Exact `f64` Single-Field Okapi BM25 (`k1 = 1.2, b = 0.75`) reference inverted index.
pub struct ReferenceOkapiBm25Index {
    urls: Vec<String>,
    canonical_keys: Vec<String>,
    doc_lens: Vec<u32>,
    avgdl: f64,
    postings: HashMap<String, Vec<(u32, u32)>>,
}

impl ReferenceOkapiBm25Index {
    pub const K1: f64 = 1.2;
    pub const B: f64 = 0.75;

    /// Builds an in-memory inverted index over `(full_url, concatenated_flat_text)` pairs.
    #[must_use]
    pub fn build(docs: &[(String, String)]) -> Self {
        let mut urls = Vec::with_capacity(docs.len());
        let mut canonical_keys = Vec::with_capacity(docs.len());
        let mut doc_lens = Vec::with_capacity(docs.len());
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut total_len: u64 = 0;

        for (idx, (full_url, text)) in docs.iter().enumerate() {
            let doc_id = idx as u32;
            urls.push(full_url.clone());
            canonical_keys.push(full_url.split('#').next().unwrap_or(full_url).to_owned());

            let tokens = tokenize_standard_bm25_words(text);
            let dl = tokens.len() as u32;
            doc_lens.push(dl);
            total_len += u64::from(dl);

            let mut tf_map: HashMap<String, u32> = HashMap::new();
            for t in tokens {
                *tf_map.entry(t).or_insert(0) += 1;
            }
            for (term, tf) in tf_map {
                postings.entry(term).or_default().push((doc_id, tf));
            }
        }

        let avgdl = if docs.is_empty() {
            1.0
        } else {
            (total_len as f64 / docs.len() as f64).max(1.0)
        };

        Self {
            urls,
            canonical_keys,
            doc_lens,
            avgdl,
            postings,
        }
    }

    /// Executes exact `f64` Okapi BM25 (`k1 = 1.2, b = 0.75`) with identical `max_per_url`
    /// canonical URL deduplication to `seark`.
    #[must_use]
    pub fn search_top_k(&self, query: &str, top_k: usize, max_per_url: usize) -> Vec<String> {
        if top_k == 0 || max_per_url == 0 || self.urls.is_empty() {
            return Vec::new();
        }
        let q_tokens: BTreeSet<String> = tokenize_standard_bm25_words(query).into_iter().collect();
        if q_tokens.is_empty() {
            return Vec::new();
        }

        let n_docs = self.urls.len() as f64;
        let mut scores: HashMap<u32, f64> = HashMap::new();

        for term in q_tokens {
            let Some(plist) = self.postings.get(&term) else {
                continue;
            };
            let df = plist.len() as f64;
            let idf = (1.0 + ((n_docs - df).max(0.0) + 0.5) / (df + 0.5)).ln();
            for &(doc_id, tf_u32) in plist {
                let tf = f64::from(tf_u32);
                let dl = f64::from(self.doc_lens[doc_id as usize]);
                let denom = tf + Self::K1 * (1.0 - Self::B + Self::B * (dl / self.avgdl));
                let contrib = idf * (tf * (Self::K1 + 1.0)) / denom;
                *scores.entry(doc_id).or_insert(0.0) += contrib;
            }
        }

        let mut cands: Vec<(u32, f64)> = scores.into_iter().collect();
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut url_counts: HashMap<&str, usize> = HashMap::new();
        let mut out = Vec::with_capacity(top_k.min(cands.len()));
        for (doc_id, _) in cands {
            let key = self.canonical_keys[doc_id as usize].as_str();
            let c = url_counts.entry(key).or_insert(0);
            if *c < max_per_url {
                *c += 1;
                out.push(self.urls[doc_id as usize].clone());
                if out.len() == top_k {
                    break;
                }
            }
        }
        out
    }
}

// ============================================================================
// Deterministic 50k / 400k Multilingual EN / JA / Code Scale Corpus Generator
// ============================================================================

#[derive(Clone, Debug)]
pub struct ScaleDocSpec {
    pub url: String,
    pub anchor: String,
    pub title: String,
    pub breadcrumb: String,
    pub doc_type: &'static str,
    pub body_text: String,
}

struct ScaleTargetSeed {
    query: &'static str,
    url_slug: &'static str,
    anchor: &'static str,
    title: &'static str,
    breadcrumb: &'static str,
    body: &'static str,
    distractor_terms: &'static str,
    is_identifier: bool,
}

const SCALE_TARGETS: &[ScaleTargetSeed] = &[
    ScaleTargetSeed {
        query: "net::quic::QuicEndpoint::connect_0rtt",
        url_slug: "net/struct.QuicEndpoint.html",
        anchor: "method.connect_0rtt",
        title: "QuicEndpoint::connect_0rtt in sys::net::quic",
        breadcrumb: "sys::net::quic",
        body: "Establishes an encrypted 0-RTT QUIC transport connection using a cached TLS session ticket and congestion controller.",
        distractor_terms: "encrypted transport connection session ticket congestion controller packet",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "storage::lsm::CompactionPlanner::pick_tier",
        url_slug: "storage/struct.CompactionPlanner.html",
        anchor: "method.pick_tier",
        title: "CompactionPlanner::pick_tier in storage::lsm",
        breadcrumb: "storage::lsm",
        body: "Selects the highest write-amplification LSM sorted run tier exceeding the tombstone ratio threshold.",
        distractor_terms: "lsm sorted run tier tombstone ratio write amplification compaction",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "crypto::aead::ChaCha20Poly1305::seal_in_place",
        url_slug: "crypto/struct.ChaCha20Poly1305.html",
        anchor: "method.seal_in_place",
        title: "ChaCha20Poly1305::seal_in_place in crypto::aead",
        breadcrumb: "crypto::aead",
        body: "Encrypts plaintext buffer in place and computes a 128-bit Poly1305 authentication tag over associated data.",
        distractor_terms: "plaintext buffer authentication tag associated data cipher nonce",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "runtime::io_uring::SubmissionQueue::push_sqe",
        url_slug: "runtime/struct.SubmissionQueue.html",
        anchor: "method.push_sqe",
        title: "SubmissionQueue::push_sqe in runtime::io_uring",
        breadcrumb: "runtime::io_uring",
        body: "Appends an asynchronous kernel I/O submission queue entry into the shared memory ring buffer without syscall overhead.",
        distractor_terms: "asynchronous kernel submission queue shared memory ring syscall",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "consensus::raft::LogReplicator::append_entries",
        url_slug: "consensus/struct.LogReplicator.html",
        anchor: "method.append_entries",
        title: "LogReplicator::append_entries in consensus::raft",
        breadcrumb: "consensus::raft",
        body: "Replicates committed state machine log entries across quorum followers and advances the leader commit index.",
        distractor_terms: "replicates committed state machine quorum followers leader commit index",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "index::wand::BlockMaxCursor::advance_shallow",
        url_slug: "index/struct.BlockMaxCursor.html",
        anchor: "method.advance_shallow",
        title: "BlockMaxCursor::advance_shallow in index::wand",
        breadcrumb: "index::wand",
        body: "Advances the posting block header pointer past 128-document blocks whose upper bound cannot beat theta.",
        distractor_terms: "posting block header upper bound threshold cursor skipping",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "alloc::arena::BumpRegion::alloc_aligned",
        url_slug: "alloc/struct.BumpRegion.html",
        anchor: "method.alloc_aligned",
        title: "BumpRegion::alloc_aligned in alloc::arena",
        breadcrumb: "alloc::arena",
        body: "Bumps the linear arena pointer forward with cache-line alignment and zero per-object deallocation overhead.",
        distractor_terms: "linear arena pointer cache line alignment deallocation slab",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "quant::rabitq::RaBitQCodebook::project_1bit",
        url_slug: "quant/struct.RaBitQCodebook.html",
        anchor: "method.project_1bit",
        title: "RaBitQCodebook::project_1bit in quant::rabitq",
        breadcrumb: "quant::rabitq",
        body: "Projects unit-norm vector embeddings onto randomized signs with asymmetric distance correction scale.",
        distractor_terms: "unit norm vector embeddings randomized signs asymmetric distance",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "security::ssrf::DnsPinGuard::connect_verified",
        url_slug: "security/struct.DnsPinGuard.html",
        anchor: "method.connect_verified",
        title: "DnsPinGuard::connect_verified in security::ssrf",
        breadcrumb: "security::ssrf",
        body: "Validates every resolved socket IP against RFC 1918 and loopback ranges before opening a pinned TCP stream.",
        distractor_terms: "resolved socket loopback private address pinned stream redirect",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "graph::pagerank::CentralitySolver::power_iterate",
        url_slug: "graph/struct.CentralitySolver.html",
        anchor: "method.power_iterate",
        title: "CentralitySolver::power_iterate in graph::pagerank",
        breadcrumb: "graph::pagerank",
        body: "Computes stationary symbol call-graph centrality scores via damped sparse power iteration.",
        distractor_terms: "stationary call graph centrality damped sparse power iteration",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "monotonic epoch rollback protection signed catalog",
        url_slug: "guide/monotonic-catalog-epoch.html",
        anchor: "rollback-defense",
        title: "Monotonic Catalog Epoch & Rollback Protection",
        breadcrumb: "Security > Registry",
        body: "Prevents replay attacks by rejecting Ed25519 signed catalog manifests whose epoch falls below the persisted high-water mark.",
        distractor_terms: "replay attacks signed catalog manifests persisted high water mark epoch",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "zero copy memory mapped section bounds checking",
        url_slug: "arch/zero-copy-checked-slice.html",
        anchor: "bounds-witness",
        title: "Zero-Copy Memory-Mapped Section Bounds Checking",
        breadcrumb: "Architecture > Safety",
        body: "Wraps immutable mmap byte slices in checked bounds witnesses so corrupted offsets return typed errors without panicking.",
        distractor_terms: "immutable mmap byte slices corrupted offsets typed errors memory mapped",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "reciprocal rank consensus fusion across search providers",
        url_slug: "arch/rrf-consensus-fusion.html",
        anchor: "consensus-gain",
        title: "Reciprocal Rank Consensus Fusion Across Search Providers",
        breadcrumb: "Architecture > L2 Meta",
        body: "Combines ranked JSON provider lists with permutation-invariant fixed-point RRF consensus gain and local provenance priority.",
        distractor_terms: "ranked provider lists permutation invariant fixed point provenance priority",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "adaptive write ahead log group commit fsync latency",
        url_slug: "storage/wal-group-commit.html",
        anchor: "batch-fsync",
        title: "Adaptive Write-Ahead Log Group Commit",
        breadcrumb: "Storage > Durability",
        body: "Batches concurrent transaction appends into a single NVMe fsync barrier to amortize tail durability latencies.",
        distractor_terms: "concurrent transaction appends nvme fsync barrier tail durability",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "work stealing deque contention backoff scheduler",
        url_slug: "runtime/work-stealing-scheduler.html",
        anchor: "steal-half",
        title: "Work-Stealing Deque Scheduler & Backoff",
        breadcrumb: "Runtime > Concurrency",
        body: "Balances skewed task queues across worker threads by stealing half of sibling deques with exponential park backoff.",
        distractor_terms: "skewed task queues worker threads sibling deques exponential backoff",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "columnar dictionary bitpacking SIMD predicate pushdown",
        url_slug: "analytics/simd-dictionary-pushdown.html",
        anchor: "predicate-scan",
        title: "Columnar Dictionary Bitpacking & SIMD Predicate Pushdown",
        breadcrumb: "Analytics > Execution",
        body: "Evaluates equality and range filters directly over bitpacked dictionary codes using AVX2 register comparisons.",
        distractor_terms: "equality range filters bitpacked dictionary codes register comparisons",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "deterministic snapshot isolation multiversion visibility",
        url_slug: "tx/mvcc-snapshot-visibility.html",
        anchor: "xmin-xmax",
        title: "Deterministic Snapshot Isolation & MVCC Visibility",
        breadcrumb: "Transactions > Isolation",
        body: "Determines tuple version visibility against active transaction horizon bitsets without blocking concurrent readers.",
        distractor_terms: "tuple version visibility active transaction horizon concurrent readers",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "incremental tree sitter syntax chunking symbol boundaries",
        url_slug: "ingest/symbol-boundary-chunking.html",
        anchor: "ast-spans",
        title: "Incremental Syntax Chunking at Symbol Boundaries",
        breadcrumb: "Ingest > Code",
        body: "Splits polyglot source files along function, struct, and heading spans while preserving enclosing module breadcrumbs.",
        distractor_terms: "polyglot source files function struct heading spans module breadcrumbs",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "bloom filter false positive tuning bits per key",
        url_slug: "index/bloom-filter-sizing.html",
        anchor: "double-hashing",
        title: "Bloom Filter False-Positive Tuning & Bits Per Key",
        breadcrumb: "Index > Filters",
        body: "Minimizes unnecessary SSTable point lookups using cache-blocked double hashing at ten bits per key.",
        distractor_terms: "unnecessary sstable point lookups cache blocked double hashing bits",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "token budget context packing strict upper bound",
        url_slug: "mcp/token-budget-packing.html",
        anchor: "slot-allocator",
        title: "Token Budget Context Packing & Strict Upper Bound",
        breadcrumb: "MCP > Grounding",
        body: "Allocates per-hit UTF-8 snippet budgets so injected LLM grounding context never exceeds the caller token ceiling.",
        distractor_terms: "allocated snippet budgets injected grounding context caller ceiling",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "分散コンセンサスとクォーラム合意ログ複製",
        url_slug: "ja/distributed-quorum-consensus.html",
        anchor: "quorum-replication",
        title: "分散コンセンサスとクォーラム合意ログ複製",
        breadcrumb: "分散システム > 合意",
        body: "過半数クォーラムへの状態機械ログ複製と任期番号の単調増加によってスプリットブレインを防止します。",
        distractor_terms: "状態機械 過半数 スプリットブレイン ネットワーク分断 リーダー選出",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "ゼロコピー共有メモリとロックフリーリングバッファ",
        url_slug: "ja/lockfree-shared-ringbuffer.html",
        anchor: "spsc-ring",
        title: "ゼロコピー共有メモリとロックフリーリングバッファ",
        breadcrumb: "システム > IPC",
        body: "Acquire-Release アトミック順序付けによりプロセス間共有メモリ上でシステムコールなしの高速メッセージ転送を実現します。",
        distractor_terms: "プロセス間 メッセージ転送 アトミック順序付け キャッシュライン 偽共有",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "転置インデックスのブロック上限枝刈り高速化",
        url_slug: "ja/inverted-index-block-pruning.html",
        anchor: "bmw-pruning",
        title: "転置インデックスのブロック上限枝刈り高速化",
        breadcrumb: "検索エンジン > 索引",
        body: "128文書ブロックごとの最大インパクト重みを保持し閾値未満のブロックを復号せずに一括スキップします。",
        distractor_terms: "文書ブロック 最大重み 閾値未満 復号スキップ ポスティングリスト",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "電子署名カタログとエポック巻き戻し攻撃防御",
        url_slug: "ja/signed-catalog-rollback-defense.html",
        anchor: "ed25519-epoch",
        title: "電子署名カタログとエポック巻き戻し攻撃防御",
        breadcrumb: "セキュリティ > 配布",
        body: "公開鍵ピン留めされた Ed25519 署名と単調増加エポック番号を検証し古いマニフェストへの差し替えを拒否します。",
        distractor_terms: "公開鍵ピン留め 古いマニフェスト 差し替え拒否 改ざん検知 ダイジェスト",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "非同期ランタイムのタスク横取りスケジューリング",
        url_slug: "ja/async-work-stealing-runtime.html",
        anchor: "worker-deque",
        title: "非同期ランタイムのタスク横取りスケジューリング",
        breadcrumb: "ランタイム > 並行処理",
        body: "各ワーカースレッドのローカル両端キューからアイドルスレッドがタスクの半分を横取りして負荷偏りを解消します。",
        distractor_terms: "ワーカースレッド ローカル両端キュー アイドルスレッド 負荷偏り 待機制御",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "マルチバージョンスナップショット分離と可視性判定",
        url_slug: "ja/mvcc-visibility-horizon.html",
        anchor: "snapshot-horizon",
        title: "マルチバージョンスナップショット分離と可視性判定",
        breadcrumb: "データベース > トランザクション",
        body: "開始時点のアクティブトランザクション集合に基づき読み取りロックなしで一貫した行バージョンを参照します。",
        distractor_terms: "アクティブトランザクション 読み取りロックなし 一貫した行バージョン ガーベジ回収",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "差分トゥームストーンビットセットとロスレスコンパクション",
        url_slug: "ja/tombstone-bitset-compaction.html",
        anchor: "lossless-merge",
        title: "差分トゥームストーンビットセットとロスレスコンパクション",
        breadcrumb: "ストレージ > LSM",
        body: "削除済み文書を世代別ビットセットで即時マスクし削除率閾値を超えた時点で単一ベースパックへ無損失統合します。",
        distractor_terms: "削除済み文書 世代別マスク 削除率閾値 無損失統合 ストレージ密度",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "プライベートアドレス遮断とDNSリバインディング対策",
        url_slug: "ja/dns-rebinding-ssrf-guard.html",
        anchor: "verified-socket",
        title: "プライベートアドレス遮断とDNSリバインディング対策",
        breadcrumb: "セキュリティ > ネットワーク",
        body: "名前解決された全ソケットIPを検証し検証済みIPへ直接TLS接続を固定することでリバインディング攻撃を防ぎます。",
        distractor_terms: "名前解決 ソケット検証 直接接続固定 内部ネットワーク ループバック遮断",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "文字種境界トークナイザと分かち書きなし日本語検索",
        url_slug: "ja/script-boundary-japanese-search.html",
        anchor: "unicode-runs",
        title: "文字種境界トークナイザと分かち書きなし日本語検索",
        breadcrumb: "言語処理 > トークン化",
        body: "漢字・ひらがな・カタカナ・英数字の遷移境界と漢字バイグラムを併用し外部形態素辞書なしで高精度検索を行います。",
        distractor_terms: "漢字バイグラム 遷移境界 外部形態素辞書なし 複合語分割 助詞除去",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "列指向ストレージの辞書圧縮とベクトル化フィルタ実行",
        url_slug: "ja/columnar-simd-filter.html",
        anchor: "dict-simd",
        title: "列指向ストレージの辞書圧縮とベクトル化フィルタ実行",
        breadcrumb: "分析基盤 > クエリ実行",
        body: "ビットパックされた辞書ID列を展開せずSIMDレジスタ比較で直接絞り込みメモリ帯域消費を最小化します。",
        distractor_terms: "辞書ID列 レジスタ比較 直接絞り込み メモリ帯域消費 キャッシュ効率",
        is_identifier: false,
    },
    ScaleTargetSeed {
        query: "キャッシュテーブルのルックアップ",
        url_slug: "cross/struct.CacheTable.html",
        anchor: "method.lookup",
        title: "CacheTable::lookup in engine::cache",
        breadcrumb: "engine::cache",
        body: "Performs lock-free shard directory lookup inside the concurrent CacheTable.",
        distractor_terms: "shard directory eviction concurrent miss hit latency",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "トークンバケットのレートリミット",
        url_slug: "cross/struct.TokenBucket.html",
        anchor: "method.rate_limit",
        title: "TokenBucket::rate_limit in gateway::throttle",
        breadcrumb: "gateway::throttle",
        body: "Enforces burst-aware request throttling using a monotonic TokenBucket refill counter.",
        distractor_terms: "burst request throttling monotonic refill counter quota",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "マークルツリーのプルーフ",
        url_slug: "cross/struct.MerkleTree.html",
        anchor: "method.proof",
        title: "MerkleTree::proof in crypto::merkle",
        breadcrumb: "crypto::merkle",
        body: "Generates a logarithmic sibling audit path proof for leaf inclusion inside a MerkleTree.",
        distractor_terms: "logarithmic sibling audit path leaf inclusion digest root",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "サーキットブレーカのトリップ",
        url_slug: "cross/struct.CircuitBreaker.html",
        anchor: "method.trip",
        title: "CircuitBreaker::trip in rpc::resilience",
        breadcrumb: "rpc::resilience",
        body: "Transitions an overloaded upstream CircuitBreaker into the open state to shed cascading failures.",
        distractor_terms: "overloaded upstream open state shed cascading failures retry",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "リングバッファのドレイン",
        url_slug: "cross/struct.RingBuffer.html",
        anchor: "method.drain",
        title: "RingBuffer::drain in collections::ring",
        breadcrumb: "collections::ring",
        body: "Consumes contiguous head-to-tail slices from a bounded RingBuffer in constant time.",
        distractor_terms: "contiguous head tail bounded capacity wrap around",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "フレームデコーダのデコンプレス",
        url_slug: "cross/struct.FrameDecoder.html",
        anchor: "method.decompress",
        title: "FrameDecoder::decompress in codec::lz",
        breadcrumb: "codec::lz",
        body: "Decompresses seekable LZ77 byte frames with strict output length verification.",
        distractor_terms: "seekable byte frames output length literal backreference",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "ビットセットのユニオン",
        url_slug: "cross/struct.BitSet.html",
        anchor: "method.union",
        title: "BitSet::union in bitmap::ops",
        breadcrumb: "bitmap::ops",
        body: "Computes word-wise bitwise OR across two 64-bit aligned BitSet masks.",
        distractor_terms: "word wise bitwise aligned masks popcount intersection",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "スキーマレジストリのバリデート",
        url_slug: "cross/struct.SchemaRegistry.html",
        anchor: "method.validate",
        title: "SchemaRegistry::validate in catalog::schema",
        breadcrumb: "catalog::schema",
        body: "Checks backward field compatibility rules across versioned SchemaRegistry descriptors.",
        distractor_terms: "backward field compatibility versioned descriptors evolution",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "イベントバスのパブリッシュ",
        url_slug: "cross/struct.EventBus.html",
        anchor: "method.publish",
        title: "EventBus::publish in messaging::bus",
        breadcrumb: "messaging::bus",
        body: "Dispatches typed topic notifications to subscribed EventBus consumers.",
        distractor_terms: "typed topic notifications subscribed consumers fanout",
        is_identifier: true,
    },
    ScaleTargetSeed {
        query: "デッドロックディテクタのサイクル",
        url_slug: "cross/struct.DeadlockDetector.html",
        anchor: "method.cycle",
        title: "DeadlockDetector::cycle in tx::lockmgr",
        breadcrumb: "tx::lockmgr",
        body: "Finds wait-for graph cycle victims inside the transaction DeadlockDetector.",
        distractor_terms: "wait graph victims transaction lock manager abort",
        is_identifier: true,
    },
];

const EN_TOPICS: &[&str] = &[
    "scheduler",
    "allocator",
    "compactor",
    "serializer",
    "transport",
    "verifier",
    "quantizer",
    "tokenizer",
    "replicator",
    "checkpoint",
    "manifest",
    "executor",
    "pipeline",
    "planner",
    "catalog",
    "snapshot",
];
const JA_TOPICS: &[&str] = &[
    "メモリ管理",
    "非同期通信",
    "索引圧縮",
    "署名検証",
    "分散合意",
    "キャッシュ制御",
    "トランザクション",
    "クエリ最適化",
    "スレッドプール",
    "ログ構造化マージ",
];
const CODE_MODULES: &[&str] = &[
    "core::mem",
    "io::net",
    "store::lsm",
    "sync::atomic",
    "crypto::sign",
    "query::plan",
    "codec::frame",
    "rpc::http",
    "index::posting",
    "metrics::hist",
];

/// Generates `num_docs` realistic multilingual EN / JA / Code technical documents
/// (`num_docs >= 200`, e.g., `50_000` or `400_000`) plus 40 ground-truth benchmark queries.
pub fn generate_multilingual_scale_corpus(num_docs: usize) -> (Vec<ScaleDocSpec>, Vec<EvalQuery>) {
    let n = num_docs.max(200);
    let mut target_positions: HashMap<usize, usize> = HashMap::with_capacity(SCALE_TARGETS.len());
    let stride = n / (SCALE_TARGETS.len() + 1);
    for (k, _) in SCALE_TARGETS.iter().enumerate() {
        let pos = ((k + 1) * stride + (k * 17) % 13).min(n - 1);
        target_positions.insert(pos, k);
    }

    let mut distractor_positions: HashMap<usize, (usize, usize)> = HashMap::new();
    let reps_per_target = if n >= 10_000 { 24usize } else { 3usize };
    for k in 0..SCALE_TARGETS.len() {
        for rep in 0..reps_per_target {
            let raw = (k * 997 + rep * (n / 29 + 7) + 31) % n;
            let mut pos = raw;
            while target_positions.contains_key(&pos) || distractor_positions.contains_key(&pos) {
                pos = (pos + 1) % n;
            }
            distractor_positions.insert(pos, (k, rep));
        }
    }

    let mut docs = Vec::with_capacity(n);
    for doc_id in 0..n {
        if let Some(&k) = target_positions.get(&doc_id) {
            let seed = &SCALE_TARGETS[k];
            docs.push(ScaleDocSpec {
                url: format!("https://docs.seark-bench.invalid/{}", seed.url_slug),
                anchor: seed.anchor.to_owned(),
                title: seed.title.to_owned(),
                breadcrumb: seed.breadcrumb.to_owned(),
                doc_type: if seed.is_identifier {
                    "method"
                } else {
                    "guide"
                },
                body_text: seed.body.to_owned(),
            });
            continue;
        }

        if let Some(&(k, rep)) = distractor_positions.get(&doc_id) {
            let seed = &SCALE_TARGETS[k];
            docs.push(ScaleDocSpec {
                url: format!(
                    "https://docs.seark-bench.invalid/notes/migration-notes-{k}-{rep}.html"
                ),
                anchor: format!("note-{rep}"),
                title: format!("Background Migration & Operational Discussion #{k}-{rep}"),
                breadcrumb: "Notes > Archive > Discussions".to_owned(),
                doc_type: "note",
                body_text: format!(
                    "Operational discussion #{rep} covering {terms} under heavy production traffic. \
                     Engineers observed {terms} interactions across multi-tenant clusters when tuning \
                     background workers, telemetry pipelines, and long-running batch jobs with {terms} \
                     diagnostics and auxiliary configuration knobs in release notes.",
                    terms = seed.distractor_terms
                ),
            });
            continue;
        }

        let mix = doc_id % 3;
        let t_en = EN_TOPICS[doc_id % EN_TOPICS.len()];
        let t_en2 = EN_TOPICS[(doc_id / 7) % EN_TOPICS.len()];
        let mod_path = CODE_MODULES[doc_id % CODE_MODULES.len()];
        let bucket = doc_id / 64;

        match mix {
            0 => {
                docs.push(ScaleDocSpec {
                    url: format!("https://docs.seark-bench.invalid/en/{t_en}/page-{bucket}.html"),
                    anchor: format!("sec-{}", doc_id % 64),
                    title: format!("{t_en} & {t_en2} Architecture Reference #{doc_id}"),
                    breadcrumb: format!("Systems > {t_en} > {t_en2}"),
                    doc_type: "guide",
                    body_text: format!(
                        "Detailed systems reference #{doc_id} describing {t_en} coordination with {t_en2} \
                         subsystem buffers, bounded latency queues, deterministic error recovery, and \
                         structured observability counters across partition group {}.",
                        doc_id % 512
                    ),
                });
            }
            1 => {
                let ja1 = JA_TOPICS[doc_id % JA_TOPICS.len()];
                let ja2 = JA_TOPICS[(doc_id / 5) % JA_TOPICS.len()];
                docs.push(ScaleDocSpec {
                    url: format!(
                        "https://docs.seark-bench.invalid/ja/topic-{}/page-{bucket}.html",
                        doc_id % 32
                    ),
                    anchor: format!("ja-{}", doc_id % 64),
                    title: format!("{ja1}と{ja2}の設計仕様 #{doc_id}"),
                    breadcrumb: format!("日本語仕様 > {ja1}"),
                    doc_type: "guide",
                    body_text: format!(
                        "技術解説ドキュメント #{doc_id}: {ja1}および{ja2}におけるレイテンシ短縮、メモリ境界検証、\
                         キャッシュ局所性の最適化、ならびにシャード番号 {} の運用指針を説明します。",
                        doc_id % 512
                    ),
                });
            }
            _ => {
                docs.push(ScaleDocSpec {
                    url: format!(
                        "https://docs.seark-bench.invalid/api/{}/item-{bucket}.html",
                        mod_path.replace("::", "/")
                    ),
                    anchor: format!("fn.op_{}", doc_id % 128),
                    title: format!(
                        "{mod_path}::WorkerNode{}::execute_step_{}",
                        doc_id % 256,
                        doc_id % 64
                    ),
                    breadcrumb: mod_path.to_owned(),
                    doc_type: "method",
                    body_text: format!(
                        "pub fn execute_step_{}(&mut self, slot: u32) -> Result<u64, EngineErr> — \
                         Executes deterministic state transition inside {mod_path} for partition {} \
                         using preallocated scratch buffers.",
                        doc_id % 64,
                        doc_id % 1024
                    ),
                });
            }
        }
    }

    let queries = SCALE_TARGETS
        .iter()
        .map(|s| EvalQuery {
            query: s.query,
            expected_url_substr: s.url_slug,
            is_identifier: s.is_identifier,
        })
        .collect();

    (docs, queries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_suite_has_25_plus_queries_of_both_kinds() {
        let suite = canonical_rust_stdlib_queries();
        assert!(suite.len() >= 25);
        assert!(suite.iter().any(|q| q.is_identifier));
        assert!(suite.iter().any(|q| !q.is_identifier));
        let ml = multilingual_rust_stdlib_queries();
        assert_eq!(ml.len(), 40);
    }

    #[test]
    fn computes_exact_hit_rates_mrr_and_ndcg() {
        let queries = vec![
            EvalQuery {
                query: "q1",
                expected_url_substr: "struct.Vec.html",
                is_identifier: true,
            },
            EvalQuery {
                query: "q2",
                expected_url_substr: "struct.HashMap.html",
                is_identifier: true,
            },
            EvalQuery {
                query: "q3",
                expected_url_substr: "struct.Arc.html",
                is_identifier: false,
            },
            EvalQuery {
                query: "q4",
                expected_url_substr: "enum.Result.html",
                is_identifier: false,
            },
        ];

        let metrics = compute_eval_metrics(&queries, |q| match q {
            "q1" => vec!["https://doc.rust-lang.org/std/vec/struct.Vec.html".to_owned()],
            "q2" => vec![
                "a".to_owned(),
                "b".to_owned(),
                "https://doc.rust-lang.org/std/collections/struct.HashMap.html".to_owned(),
            ],
            "q3" => vec![
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned(),
                "https://doc.rust-lang.org/std/sync/struct.Arc.html".to_owned(),
            ],
            _ => vec!["x".to_owned()],
        });

        assert_eq!(metrics.total_queries, 4);
        assert!((metrics.hit_at_1 - 0.25).abs() < 1e-9);
        assert!((metrics.hit_at_3 - 0.50).abs() < 1e-9);
        assert!((metrics.hit_at_5 - 0.75).abs() < 1e-9);
        let expected_mrr = (1.0 + 1.0 / 3.0 + 1.0 / 5.0) / 4.0;
        assert!((metrics.mrr_at_10 - expected_mrr).abs() < 1e-9);
        let expected_ndcg = (1.0 / 2.0f64.log2() + 1.0 / 4.0f64.log2() + 1.0 / 6.0f64.log2()) / 4.0;
        assert!((metrics.ndcg_at_10 - expected_ndcg).abs() < 1e-9);
        assert!(format_metrics_report(&metrics).contains("NDCG@10="));
    }

    #[test]
    fn reference_okapi_bm25_and_scale_generator_work() {
        let (docs, queries) = generate_multilingual_scale_corpus(300);
        assert_eq!(docs.len(), 300);
        assert_eq!(queries.len(), 40);

        let flat: Vec<(String, String)> = docs
            .iter()
            .map(|d| {
                (
                    format!("{}#{}", d.url, d.anchor),
                    format!("{} {} {} {}", d.title, d.anchor, d.breadcrumb, d.body_text),
                )
            })
            .collect();
        let bm25 = ReferenceOkapiBm25Index::build(&flat);
        let hits = bm25.search_top_k("monotonic epoch rollback protection signed catalog", 5, 2);
        assert!(!hits.is_empty());
        assert!(hits[0].contains("monotonic-catalog-epoch.html"));
    }

    #[test]
    fn percentile_computation_and_ms_conversion() {
        let samples = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        assert_eq!(percentile_us(&samples, 0.50), 60);
        assert_eq!(percentile_us(&samples, 0.95), 100);
        assert_eq!(percentile_us(&samples, 0.99), 100);
        assert_eq!(percentile_us(&[], 0.50), 0);
    }
}
