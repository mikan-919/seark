// SPDX-License-Identifier: MIT OR Apache-2.0
//! Self-contained evaluation benchmark harness for `seark` retrieval quality
//! (`Hit@1`, `Hit@3`, `Hit@5`, `MRR@10`) and query latency (`p50`, `p95`, `p99`).

#![forbid(unsafe_code)]
#![cfg_attr(not(test), allow(dead_code))]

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
        // Identifier queries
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
        // Natural-language / conceptual queries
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

/// Evaluates `search_fn` over `queries`, returning `Hit@1`, `Hit@3`, `Hit@5`,
/// `MRR@10`, and `p50`/`p95`/`p99` query latencies in both microseconds and milliseconds.
///
/// `search_fn` receives each query string and returns ranked candidate URLs/paths
/// (top-10 evaluated).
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
        "queries={} Hit@1={:.3} Hit@3={:.3} Hit@5={:.3} MRR@10={:.3} p50={}us ({:.3}ms) p95={}us ({:.3}ms) p99={}us ({:.3}ms)",
        metrics.total_queries,
        metrics.hit_at_1,
        metrics.hit_at_3,
        metrics.hit_at_5,
        metrics.mrr_at_10,
        metrics.p50_us,
        metrics.p50_ms,
        metrics.p95_us,
        metrics.p95_ms,
        metrics.p99_us,
        metrics.p99_ms,
    )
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
    }

    #[test]
    fn computes_exact_hit_rates_and_mrr() {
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
            // Hit at rank 1
            "q1" => vec!["https://doc.rust-lang.org/std/vec/struct.Vec.html".to_owned()],
            // Hit at rank 3
            "q2" => vec![
                "a".to_owned(),
                "b".to_owned(),
                "https://doc.rust-lang.org/std/collections/struct.HashMap.html".to_owned(),
            ],
            // Hit at rank 5
            "q3" => vec![
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned(),
                "https://doc.rust-lang.org/std/sync/struct.Arc.html".to_owned(),
            ],
            // Miss
            _ => vec!["x".to_owned()],
        });

        assert_eq!(metrics.total_queries, 4);
        assert!((metrics.hit_at_1 - 0.25).abs() < 1e-9);
        assert!((metrics.hit_at_3 - 0.50).abs() < 1e-9);
        assert!((metrics.hit_at_5 - 0.75).abs() < 1e-9);
        let expected_mrr = (1.0 + 1.0 / 3.0 + 1.0 / 5.0) / 4.0;
        assert!((metrics.mrr_at_10 - expected_mrr).abs() < 1e-9);
        assert!(format_metrics_report(&metrics).contains("MRR@10="));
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
