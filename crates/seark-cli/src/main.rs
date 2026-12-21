// SPDX-License-Identifier: MIT OR Apache-2.0
//! `seark` CLI — deterministic `.srk` v1 pack builder (TSV/Markdown & `rustdoc` HTML),
//! tombstone builder, zero-copy bundle verifier, L1 hybrid search engine, and benchmark runner.

#![forbid(unsafe_code)]

mod eval_bench;
mod json_rpc;
mod mcp_server;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use mcp_server::{
    LiveGroundingFetcher, McpEngine, McpServerConfig, MountedPackDescriptor, NoopOfflineFetcher,
    serve_http, serve_stdio,
};
use seark_core::budget::{BudgetPackConfig, pack_search_hits};
use seark_core::compaction::{CompactionOptions, build_upsert_tombstones, compact_pack_mount};
use seark_core::ed25519::{MinisignPublicKey, ed25519_public_key_from_seed, sign_minisign};
use seark_core::hash::xxh3_64;
use seark_core::l0_memory::{
    DEFAULT_PROMOTE_MIN_HITS, MemoryEntryInput, is_l0_memory_hit, merge_l0_and_l1_responses,
};
use seark_core::l1_engine::{
    PackMount, RankerMode, SearchKernels, SearchParams, SearchResponse, SearchTimings,
    default_dense_adc, search_packs_with_ranker,
};
use seark_core::l2_aggregator::{L2Mode, L2TimeRange, is_l2_web_hit, merge_local_and_l2_responses};
use seark_core::rabitq::{encode_rabitq_doc, encode_sq4_doc};
use seark_core::section_codec::{
    DocMetaInput, DocSparseFields, MetaSectionView, build_body_section, build_ident_section,
    build_metadata_section, build_sparse_section, decode_body_chunk, encode_text_dense_f32,
    pack_binary1b_from_f32, tokenize_bm25f_corpus,
};
use seark_core::srk_format::{DenseQuant, SectionKind, SrkFlags, SrkView};
use seark_core::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};
use seark_core::tombstone::{TombstoneFileBuilder, TombstoneFileView};
use seark_core::worktree_lsm::{WORKTREE_DEFAULT_DENSE_DIM, is_workspace_code_url};
use seark_io::fetcher::{DEFAULT_MAX_CHARS, FetchOptions, GroundingFetcher};
use seark_io::l2_providers::{
    L2RuntimeConfig, LiveL2JsonExecutor, cache_l2_hits_into_l0_memory, default_l2_config_path,
    execute_l2_meta_search, parse_provider_csv,
};
use seark_io::memory_store::{
    DiskPromoteConfig, current_epoch_secs, load_or_init_memory_store, promote_l0_to_standalone_srk,
    promote_l0_to_store_pack, resolve_default_memory_path, save_memory_store_atomic,
};
use seark_io::registry::{
    DEFAULT_REGISTRY_PUBKEY, DEFAULT_REGISTRY_URL, HttpRegistrySource, LocalDirRegistrySource,
    SyncOptions, default_store_dir, hex_encode_32, list_remote_registry_packs,
    list_store_packs_fast, open_store_pack_fast, resolve_registry_location, sync_registry_packs,
};
use seark_io::rustdoc_ingest::{RustdocIngestOptions, ingest_rustdoc_html_dir};
use seark_io::workspace_hints::resolve_workspace_hints;
use seark_io::worktree_sync::{
    WorktreeSyncOptions, inspect_worktree_pack_status, open_worktree_pack_fast, sync_worktree_pack,
};
use seark_io::{VerifiedPackBundle, verify_single_srk};

const DEFAULT_MODEL_ID: &str = "seark-m1-featurehash-v1";
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackMode {
    EmbedUrlOnly,
    FullText,
}

#[derive(Debug, Clone)]
struct ChunkRecord {
    url: String,
    anchor: String,
    title: String,
    breadcrumb: String,
    doc_type: String,
    scope_tag: String,
    updated_epoch_days: u16,
    body_text: String,
}

fn verify_simd_kernel_sanity() -> Result<(), String> {
    let probe = [-128i8, 127, -64, 64];
    let got = seark_simd::dot_i8(&probe, &probe);
    if got != 40_705 {
        return Err(format!("SIMD self-check failed: expected 40705, got {got}"));
    }
    let lut = [[10u8; 16], [20u8; 16]];
    let lut_sum = seark_simd::rabitq_lut_sum_u8(&lut, &[0x35u8]);
    if lut_sum != 30 {
        return Err(format!(
            "RaBitQ LUT self-check failed: expected 30, got {lut_sum}"
        ));
    }
    Ok(())
}

fn simd_dense_adc(q_i8: &[i8], d_bytes: &[u8], quant: DenseQuant, dense_dim: usize) -> i32 {
    match quant {
        DenseQuant::Binary1b if q_i8.len() == d_bytes.len() * 8 => {
            seark_simd::asymmetric_dot_binary1b(q_i8, d_bytes)
        }
        DenseQuant::Sq4 if q_i8.len() == d_bytes.len() * 2 => {
            // Centered SQ4 integer dot: sum q_i * (nibble_i - 8) = sum q_i * nibble_i - 8 * sum q_i.
            let raw = seark_simd::sq4_nibble_dot_i8(q_i8, d_bytes);
            let q_sum: i32 = q_i8.iter().map(|&x| i32::from(x)).sum();
            raw.wrapping_sub(8i32.wrapping_mul(q_sum))
        }
        _ => default_dense_adc(q_i8, d_bytes, quant, dense_dim),
    }
}

fn simd_search_kernels() -> SearchKernels<'static> {
    SearchKernels {
        dense_adc: &simd_dense_adc,
        rabitq_lut_sum: &seark_simd::rabitq_lut_sum_u8,
    }
}

fn current_epoch_days() -> u16 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    u16::try_from(secs / 86_400).unwrap_or(u16::MAX)
}

fn main() -> ExitCode {
    if let Err(msg) = verify_simd_kernel_sanity() {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h" | "help") {
        print_help();
        return Ok(());
    }
    if matches!(args[0].as_str(), "--version" | "-V") {
        println!("seark {VERSION}");
        return Ok(());
    }

    match args[0].as_str() {
        "pack" => {
            let sub = args.get(1).map(String::as_str).unwrap_or("");
            match sub {
                "build" => cmd_pack_build(&args[2..]),
                "reindex" => cmd_pack_reindex(&args[2..]),
                "tombstones" => cmd_pack_tombstones(&args[2..]),
                "compact" => cmd_pack_compact(&args[2..]),
                "upsert-tombstones" => cmd_pack_upsert_tombstones(&args[2..]),
                "sign-catalog" => cmd_pack_sign_catalog(&args[2..]),
                _ => Err(
                    "usage: seark pack <build|reindex|tombstones|compact|upsert-tombstones|sign-catalog> [options]"
                        .to_owned(),
                ),
            }
        }
        "registry" => cmd_registry(&args[1..]),
        "sync" => cmd_sync(&args[1..]),
        "workspace" => cmd_workspace(&args[1..]),
        "memory" => cmd_memory(&args[1..]),
        "l2" => cmd_l2(&args[1..]),
        "fetch" => cmd_fetch(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "search" => cmd_search(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err(format!("unknown command '{other}'; run 'seark --help'")),
    }
}

fn print_help() {
    println!(
        "\
seark {VERSION} — Clean-room local-first sparse-dense hybrid search & MCP grounding engine

USAGE:
    seark registry [list] [--registry <url_or_dir>] [--store <store_dir>] [--pubkey <RWQ...|64hex>] [--allow-unsigned] [--json]
    seark sync [<pack_id>...] [--pack <id>...] [--registry <url_or_dir>] [--store <store_dir>] [--pubkey <RWQ...|64hex>] [--require-signature] [--allow-unsigned] [--auto-compact] [--json]
    seark workspace <sync|status> [--workspace-dir <dir>] [--store <store_dir>] [--pack-id <id>] [--scope-tag <tag>] [--force-rebuild] [--force-compact] [--force-hash] [--json]
    seark search <query> [--packs <id_or_file.srk,...>] [--store <store_dir>] [--delta <delta.srk>...] [--tombstones <tombstones.bin>] [--ranker <hybrid|bm25>] [--memory <file.smem> | --no-memory] [--workspace-code] [--l2 <off|auto|always>] [--l2-providers <csv>] [--l2-timeout-ms <ms>] [--l2-time-range <any|day|week|month|year>] [--l2-json-url <url>] [--l2-cache-memory] [--top-k 5] [--max-per-url 2] [--scope <tag>] [--prefer-scope <tag>] [--workspace-hints [--workspace-dir <dir>]] [--budget-tokens <N>] [--passthrough] [--min-score <0.0..1.0>] [--compact-context] [--json]
    seark l2 <status|search> [<query>] [--providers <csv>] [--timeout-ms <ms>] [--time-range <any|day|week|month|year>] [--custom-json-url <url>] [--top-k 5] [--budget-tokens <N>] [--save-memory] [--compact-context] [--json]
    seark memory <save|list|delete|gc|promote> [options]
    seark mcp [--stdio | --http 127.0.0.1:29484] [--packs <id_or_file.srk,...>] [--store <store_dir>] [--delta <delta.srk>...] [--tombstones <tombstones.bin>] [--memory <file.smem> | --no-memory] [--workspace-code] [--workspace-hints [--workspace-dir <dir>]] [--l2 <off|auto|always>] [--l2-providers <csv>] [--l2-timeout-ms <ms>] [--l2-json-url <url>] [--offline]
    seark fetch <url> [--anchor <id>] [--max-chars 4000] [--ignore-robots] [--json]
    seark pack build (--input <dir> | --rustdoc-html <dir>) --out <file.srk> [--mode embed_url_only|full_text] [--quant rabitq|binary1b] [--fine-sq4] [--gen-id 0] [--pack-id <name>] [--scope-tag <tag>] [--url-prefix <url>] [--max-files <N>] [--max-chunks <N>] [--dense-dim 512] [--tombstones-out <tombstones.bin>]
    seark pack reindex <in.srk> --out <out.srk> [--json]
    seark pack tombstones --pack-id <name> --seq <u64> --spec <gen:num_docs:id1,id2;...> --out <tombstones.bin>
    seark pack compact <base.srk> [--delta <delta.srk>...] [--tombstones <tombstones.bin>] --out <new_base.srk> [--if-needed] [--no-upsert-dedup] [--json]
    seark pack upsert-tombstones <base.srk> [--delta <delta.srk>...] [--tombstones <prev.bin>] [--seq <u64>] --out <tombstones.bin>
    seark pack sign-catalog --seed-hex <64hex> [--key-id <8chars>] [--comment <text>] --in <catalog.toml> --out <catalog.toml.minisig>
    seark verify <base.srk> [--delta <delta.srk>...] [--tombstones <tombstones.bin>] [--json]
    seark bench [<base.srk> | --scale-docs <N>] [--delta <delta.srk>...] [--tombstones <tombstones.bin>] [--ranker <hybrid|bm25>] [--suite <en28|multilingual40>] [--compare-bm25] [--dense-dim <64..4096>] [--iters 3] [--json]

OPTIONS:
    -h, --help       Print help information
    -V, --version    Print version information"
    );
}

fn cmd_pack_build(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--tombstones-only") {
        let filtered: Vec<String> = args
            .iter()
            .filter(|a| a.as_str() != "--tombstones-only")
            .cloned()
            .collect();
        return cmd_pack_tombstones(&filtered);
    }

    let mut input_dir: Option<PathBuf> = None;
    let mut rustdoc_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut mode = PackMode::EmbedUrlOnly;
    let mut quant = DenseQuant::RaBitQ;
    let mut fine_sq4 = false;
    let mut gen_id: u16 = 0;
    let mut pack_id_name = String::from("default-pack");
    let mut scope_tag = String::from("default");
    let mut url_prefix = String::from("https://doc.rust-lang.org/std");
    let mut max_files: Option<usize> = None;
    let mut max_chunks: Option<usize> = None;
    let mut dense_dim: u16 = 512;
    let mut tombstones_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input_dir = Some(PathBuf::from(next_val(args, &mut i, "--input")?)),
            "--rustdoc-html" => {
                rustdoc_dir = Some(PathBuf::from(next_val(args, &mut i, "--rustdoc-html")?))
            }
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--mode" => {
                let raw = next_val(args, &mut i, "--mode")?;
                mode = match raw {
                    "embed_url_only" => PackMode::EmbedUrlOnly,
                    "full_text" => PackMode::FullText,
                    _ => {
                        return Err(format!(
                            "invalid --mode '{raw}' (expected embed_url_only|full_text)"
                        ));
                    }
                };
            }
            "--quant" => {
                let raw = next_val(args, &mut i, "--quant")?;
                quant = match raw {
                    "rabitq" => DenseQuant::RaBitQ,
                    "binary1b" => DenseQuant::Binary1b,
                    _ => {
                        return Err(format!(
                            "invalid --quant '{raw}' (expected rabitq|binary1b)"
                        ));
                    }
                };
            }
            "--fine-sq4" => fine_sq4 = true,
            "--gen-id" => {
                gen_id = next_val(args, &mut i, "--gen-id")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --gen-id integer".to_owned())?;
            }
            "--pack-id" => pack_id_name = next_val(args, &mut i, "--pack-id")?.to_owned(),
            "--scope-tag" => scope_tag = next_val(args, &mut i, "--scope-tag")?.to_owned(),
            "--url-prefix" => url_prefix = next_val(args, &mut i, "--url-prefix")?.to_owned(),
            "--max-files" => {
                max_files = Some(
                    next_val(args, &mut i, "--max-files")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --max-files integer".to_owned())?,
                );
            }
            "--max-chunks" => {
                max_chunks = Some(
                    next_val(args, &mut i, "--max-chunks")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --max-chunks integer".to_owned())?,
                );
            }
            "--dense-dim" => {
                dense_dim = next_val(args, &mut i, "--dense-dim")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --dense-dim integer".to_owned())?;
            }
            "--tombstones-out" => {
                tombstones_out = Some(PathBuf::from(next_val(args, &mut i, "--tombstones-out")?))
            }
            other => return Err(format!("unknown option '{other}' for 'pack build'")),
        }
        i += 1;
    }

    if input_dir.is_some() == rustdoc_dir.is_some() {
        return Err("provide exactly one of --input <dir> or --rustdoc-html <dir>".to_owned());
    }
    let out_path = out_path.ok_or_else(|| "missing required --out <file.srk>".to_owned())?;
    if !(64..=4096).contains(&dense_dim) || !dense_dim.is_multiple_of(64) {
        return Err("--dense-dim must be a multiple of 64 in 64..=4096".to_owned());
    }

    let now_days = current_epoch_days();
    let (chunks, tombstones_by_gen) = if let Some(ref rd_root) = rustdoc_dir {
        let opts = RustdocIngestOptions {
            url_prefix,
            root_crate: None,
            scope_tag: scope_tag.clone(),
            updated_epoch_days: now_days,
            max_files,
            max_chunks,
            max_body_chars: 1_200,
        };
        let ingested = ingest_rustdoc_html_dir(rd_root, &opts)
            .map_err(|e| format!("rustdoc ingest failed: {e}"))?;
        let mapped: Vec<ChunkRecord> = ingested
            .into_iter()
            .map(|c| ChunkRecord {
                url: c.url,
                anchor: c.anchor,
                title: c.title,
                breadcrumb: c.breadcrumb,
                doc_type: c.doc_type,
                scope_tag: c.scope_tag,
                updated_epoch_days: c.updated_epoch_days,
                body_text: c.body_text,
            })
            .collect();
        (mapped, BTreeMap::new())
    } else {
        let dir = input_dir.as_ref().expect("checked");
        let loaded = load_chunks(dir, &scope_tag, now_days)?;
        let tb = load_tombstones_txt(&dir.join("tombstones.txt"))?;
        (loaded, tb)
    };

    if chunks.is_empty() {
        return Err("no chunks found in input source".to_owned());
    }
    let num_docs =
        u32::try_from(chunks.len()).map_err(|_| "document count exceeds u32::MAX".to_owned())?;
    let local_deleted: Vec<u32> = tombstones_by_gen
        .get(&gen_id)
        .map(|s| s.iter().copied().filter(|&id| id < num_docs).collect())
        .unwrap_or_default();

    let pack_id_hash = xxh3_64(pack_id_name.as_bytes());
    let model_id_hash = xxh3_64(DEFAULT_MODEL_ID.as_bytes());

    let mut flag_bits = SrkFlags::UNIT_NORM_DENSE;
    if gen_id > 0 {
        flag_bits |= SrkFlags::IS_DELTA;
    }
    if fine_sq4 {
        flag_bits |= SrkFlags::HAS_FINE_DENSE;
    }
    if mode == PackMode::FullText {
        flag_bits |= SrkFlags::HAS_BODY_CHUNKS;
    }
    let flags = SrkFlags::from_bits(flag_bits).ok_or_else(|| "invalid SrkFlags".to_owned())?;

    let tombstone_payload = encode_tombstone_bitset(num_docs, &local_deleted)
        .map_err(|e| format!("failed to encode inline tombstones: {e}"))?;

    let dim_usize = usize::from(dense_dim);
    let coarse_stride = match quant {
        DenseQuant::RaBitQ => 4 + dim_usize / 8,
        DenseQuant::Binary1b => dim_usize / 8,
        _ => unreachable!(),
    };
    let mut dense_coarse_payload = Vec::with_capacity(chunks.len() * coarse_stride);
    let mut dense_fine_payload = if fine_sq4 {
        Vec::with_capacity(chunks.len() * (4 + dim_usize / 2))
    } else {
        Vec::new()
    };
    let mut ident_texts = Vec::with_capacity(chunks.len());
    let mut bm25f_fields = Vec::with_capacity(chunks.len());
    let mut meta_inputs = Vec::with_capacity(chunks.len());

    for c in &chunks {
        ident_texts.push(format!("{} {} {}", c.title, c.breadcrumb, c.body_text));
        bm25f_fields.push(DocSparseFields {
            title: &c.title,
            anchor: &c.anchor,
            breadcrumb: &c.breadcrumb,
            body: &c.body_text,
        });
        meta_inputs.push(DocMetaInput {
            url: c.url.clone(),
            anchor: c.anchor.clone(),
            title: c.title.clone(),
            breadcrumb: c.breadcrumb.clone(),
            doc_type: c.doc_type.clone(),
            updated_epoch_days: c.updated_epoch_days,
            scope_tag: c.scope_tag.clone(),
        });
    }

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);
    if chunks.len() >= 512 && n_threads > 1 {
        let batch = ident_texts.len().div_ceil(n_threads);
        let encoded_batches: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|s| {
            let handles: Vec<_> = ident_texts
                .chunks(batch)
                .map(|slice| {
                    s.spawn(move || {
                        let mut c_buf = Vec::with_capacity(slice.len() * coarse_stride);
                        let mut f_buf = if fine_sq4 {
                            Vec::with_capacity(slice.len() * (4 + dim_usize / 2))
                        } else {
                            Vec::new()
                        };
                        for txt in slice {
                            let emb = encode_text_dense_f32(txt, dim_usize);
                            match quant {
                                DenseQuant::RaBitQ => {
                                    c_buf.extend_from_slice(&encode_rabitq_doc(&emb))
                                }
                                DenseQuant::Binary1b => {
                                    c_buf.extend_from_slice(&pack_binary1b_from_f32(&emb))
                                }
                                _ => unreachable!(),
                            }
                            if fine_sq4 {
                                f_buf.extend_from_slice(&encode_sq4_doc(&emb));
                            }
                        }
                        (c_buf, f_buf)
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for (c_part, f_part) in encoded_batches {
            dense_coarse_payload.extend_from_slice(&c_part);
            if fine_sq4 {
                dense_fine_payload.extend_from_slice(&f_part);
            }
        }
    } else {
        for txt in &ident_texts {
            let emb = encode_text_dense_f32(txt, dim_usize);
            match quant {
                DenseQuant::RaBitQ => {
                    dense_coarse_payload.extend_from_slice(&encode_rabitq_doc(&emb))
                }
                DenseQuant::Binary1b => {
                    dense_coarse_payload.extend_from_slice(&pack_binary1b_from_f32(&emb))
                }
                _ => unreachable!(),
            }
            if fine_sq4 {
                dense_fine_payload.extend_from_slice(&encode_sq4_doc(&emb));
            }
        }
    }

    let sparse_docs = tokenize_bm25f_corpus(&bm25f_fields);
    let sparse_payload = build_sparse_section(&sparse_docs);
    let ident_refs: Vec<&str> = ident_texts.iter().map(String::as_str).collect();
    let (ident_elem_count, ident_payload) = build_ident_section(&ident_refs);
    let meta_payload = build_metadata_section(&meta_inputs);

    let mut sections = vec![
        SrkSectionInput {
            kind: SectionKind::TombstoneBitset,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: tombstone_payload,
        },
        SrkSectionInput {
            kind: SectionKind::DenseCoarse,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: dense_coarse_payload,
        },
    ];

    if fine_sq4 {
        sections.push(SrkSectionInput {
            kind: SectionKind::DenseFine,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: dense_fine_payload,
        });
    }

    sections.push(SrkSectionInput {
        kind: SectionKind::SparseInverted,
        flags: 0,
        elem_count: u64::from(num_docs),
        payload: sparse_payload,
    });
    sections.push(SrkSectionInput {
        kind: SectionKind::IdentifierInverted,
        flags: 0,
        elem_count: ident_elem_count,
        payload: ident_payload,
    });
    sections.push(SrkSectionInput {
        kind: SectionKind::CompactMetadata,
        flags: 0,
        elem_count: u64::from(num_docs),
        payload: meta_payload,
    });

    if mode == PackMode::FullText {
        let body_refs: Vec<&str> = chunks.iter().map(|c| c.body_text.as_str()).collect();
        sections.push(SrkSectionInput {
            kind: SectionKind::BodyChunks,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: build_body_section(&body_refs),
        });
    }

    let srk_bytes = SrkBuilder::build_pack(
        &SrkPackMeta {
            flags,
            num_docs,
            dense_dim,
            dense_quant: quant,
            model_id_hash,
            generation_id: gen_id,
            pack_id_hash,
        },
        sections,
    )
    .map_err(|e| format!("failed to build SRK: {e}"))?;

    write_file_with_parents(&out_path, &srk_bytes)?;

    if let Some(tb_out) = tombstones_out {
        let mut builder = TombstoneFileBuilder::new(pack_id_hash, 1);
        if tombstones_by_gen.is_empty() {
            builder
                .add_generation(gen_id, num_docs, &[])
                .map_err(|e| format!("failed to build tombstones: {e}"))?;
        } else {
            for (g, ids) in &tombstones_by_gen {
                let ids_vec: Vec<u32> = ids.iter().copied().collect();
                let max_id = ids_vec.iter().copied().max().unwrap_or(0);
                let g_docs = if *g == gen_id {
                    num_docs
                } else {
                    max_id.saturating_add(1)
                };
                builder
                    .add_generation(*g, g_docs, &ids_vec)
                    .map_err(|e| format!("failed to add tombstone gen {g}: {e}"))?;
            }
        }
        let tb_bytes = builder
            .build()
            .map_err(|e| format!("failed to serialize tombstones: {e}"))?;
        write_file_with_parents(&tb_out, &tb_bytes)?;
    }

    println!(
        "built {} (gen_id={gen_id}, docs={num_docs}, quant={:?}, fine_sq4={fine_sq4}, mode={}, bytes={})",
        out_path.display(),
        quant,
        match mode {
            PackMode::EmbedUrlOnly => "embed_url_only",
            PackMode::FullText => "full_text",
        },
        srk_bytes.len()
    );
    Ok(())
}

fn cmd_pack_tombstones(args: &[String]) -> Result<(), String> {
    let mut pack_id_name: Option<String> = None;
    let mut seq: u64 = 1;
    let mut spec: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pack-id" => pack_id_name = Some(next_val(args, &mut i, "--pack-id")?.to_owned()),
            "--seq" => {
                seq = next_val(args, &mut i, "--seq")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seq integer".to_owned())?;
            }
            "--spec" => spec = Some(next_val(args, &mut i, "--spec")?.to_owned()),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            other => return Err(format!("unknown option '{other}' for 'pack tombstones'")),
        }
        i += 1;
    }

    let pack_id_name =
        pack_id_name.ok_or_else(|| "missing required --pack-id <name>".to_owned())?;
    let spec =
        spec.ok_or_else(|| "missing required --spec <gen:num_docs:id1,id2;...>".to_owned())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <tombstones.bin>".to_owned())?;

    let mut builder = TombstoneFileBuilder::new(xxh3_64(pack_id_name.as_bytes()), seq);
    for entry in spec.split(';').filter(|s| !s.trim().is_empty()) {
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() != 3 {
            return Err(format!(
                "invalid --spec segment '{entry}' (expected gen:num_docs:id1,id2)"
            ));
        }
        let gen_id = parts[0]
            .parse::<u16>()
            .map_err(|_| format!("invalid gen_id in '{entry}'"))?;
        let num_docs = parts[1]
            .parse::<u32>()
            .map_err(|_| format!("invalid num_docs in '{entry}'"))?;
        let deleted_ids: Vec<u32> = if parts[2].trim().is_empty() {
            Vec::new()
        } else {
            parts[2]
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse::<u32>()
                        .map_err(|_| format!("invalid doc_id '{s}' in '{entry}'"))
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        builder
            .add_generation(gen_id, num_docs, &deleted_ids)
            .map_err(|e| format!("failed to add generation {gen_id}: {e}"))?;
    }

    let bytes = builder
        .build()
        .map_err(|e| format!("failed to build tombstones file: {e}"))?;
    write_file_with_parents(&out_path, &bytes)?;
    println!(
        "built {} (seq={seq}, bytes={})",
        out_path.display(),
        bytes.len()
    );
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut base_path: Option<PathBuf> = None;
    let mut delta_paths: Vec<PathBuf> = Vec::new();
    let mut tombstones_path: Option<PathBuf> = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--delta" => delta_paths.push(PathBuf::from(next_val(args, &mut i, "--delta")?)),
            "--tombstones" => {
                tombstones_path = Some(PathBuf::from(next_val(args, &mut i, "--tombstones")?))
            }
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'verify'"));
            }
            path => {
                if base_path.is_some() {
                    return Err("only one base .srk positional argument is allowed".to_owned());
                }
                base_path = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let base_path = base_path.ok_or_else(|| "missing required <base.srk> path".to_owned())?;
    let report = if delta_paths.is_empty() && tombstones_path.is_none() {
        verify_single_srk(&base_path).map_err(|e| e.to_string())?
    } else {
        VerifiedPackBundle::open_and_verify(&base_path, &delta_paths, tombstones_path.as_deref())
            .map_err(|e| e.to_string())?
            .report()
            .clone()
    };

    let base_file_b3 = fs::read(&base_path)
        .map(|b| hex_encode_32(&seark_core::hash::blake3_hash(&b)))
        .map_err(|e| format!("failed to read '{}': {e}", base_path.display()))?;

    if json_output {
        let elapsed_ms = (report.elapsed_micros as f64) / 1000.0;
        println!(
            "{{\"pack_id_hash\":\"{:016x}\",\"model_id_hash\":\"{:016x}\",\"file_blake3\":\"{}\",\"base_docs\":{},\"delta_count\":{},\"delta_docs\":{},\"deleted_docs\":{},\"live_docs\":{},\"compaction_needed\":{},\"elapsed_us\":{},\"elapsed_ms\":{elapsed_ms:.3}}}",
            report.pack_id_hash,
            report.model_id_hash,
            base_file_b3,
            report.base_docs,
            report.delta_count,
            report.delta_docs,
            report.deleted_docs,
            report.live_docs,
            report.compaction_needed,
            report.elapsed_micros,
        );
    } else {
        let elapsed_ms = (report.elapsed_micros as f64) / 1000.0;
        println!("VERIFIED OK");
        println!("  pack_id_hash:      {:016x}", report.pack_id_hash);
        println!("  model_id_hash:     {:016x}", report.model_id_hash);
        println!("  file_blake3:       {base_file_b3}");
        println!("  base_docs:         {}", report.base_docs);
        println!("  delta_count:       {}", report.delta_count);
        println!("  delta_docs:        {}", report.delta_docs);
        println!("  deleted_docs:      {}", report.deleted_docs);
        println!("  live_docs:         {}", report.live_docs);
        println!("  compaction_needed: {}", report.compaction_needed);
        println!(
            "  elapsed_us:        {} ({elapsed_ms:.3} ms)",
            report.elapsed_micros
        );
    }
    Ok(())
}

fn mount_bundle_view<'a>(bundle: &'a VerifiedPackBundle) -> Result<PackMount<'a>, String> {
    let base_view = SrkView::parse_structural(bundle.base_bytes()).map_err(|e| e.to_string())?;
    let mut delta_views = Vec::with_capacity(bundle.deltas().len());
    for d in bundle.deltas() {
        delta_views.push(SrkView::parse_structural(d.as_slice()).map_err(|e| e.to_string())?);
    }
    let sidecar = match bundle.tombstone_bytes() {
        Some(tb) => Some(TombstoneFileView::parse(tb).map_err(|e| e.to_string())?),
        None => None,
    };
    PackMount::new(base_view, delta_views, sidecar).map_err(|e| e.to_string())
}

fn cmd_search(args: &[String]) -> Result<(), String> {
    let mut query: Option<String> = None;
    let mut base_paths: Vec<PathBuf> = Vec::new();
    let mut store_dir: Option<PathBuf> = None;
    let mut delta_paths: Vec<PathBuf> = Vec::new();
    let mut tombstones_path: Option<PathBuf> = None;
    let mut top_k: usize = 5;
    let mut max_per_url: usize = 2;
    let mut hard_scope: Option<String> = None;
    let mut preferred_scope: Option<String> = None;
    let mut use_workspace_hints = false;
    let mut use_workspace_code = false;
    let mut workspace_dir = PathBuf::from(".");
    let mut budget_tokens: Option<usize> = None;
    let mut passthrough = false;
    let mut min_score_q16: Option<u32> = None;
    let mut compact_context = false;
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut no_memory = false;
    let mut l2_mode = L2Mode::Off;
    let mut l2_providers_opt: Option<Vec<String>> = None;
    let mut l2_timeout_ms_opt: Option<u64> = None;
    let mut l2_time_range = L2TimeRange::Any;
    let mut l2_json_url_opt: Option<String> = None;
    let mut l2_cache_memory = false;
    let mut ranker_mode = RankerMode::Hybrid;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ranker" => {
                let raw = next_val(args, &mut i, "--ranker")?;
                ranker_mode = RankerMode::parse(raw)
                    .ok_or_else(|| format!("invalid --ranker '{raw}' (expected hybrid or bm25)"))?;
            }
            "--packs" | "--pack" => {
                let raw = next_val(args, &mut i, "--packs")?;
                for p in raw.split(',').filter(|s| !s.trim().is_empty()) {
                    base_paths.push(PathBuf::from(p.trim()));
                }
            }
            "--store" => store_dir = Some(PathBuf::from(next_val(args, &mut i, "--store")?)),
            "--delta" => delta_paths.push(PathBuf::from(next_val(args, &mut i, "--delta")?)),
            "--tombstones" => {
                tombstones_path = Some(PathBuf::from(next_val(args, &mut i, "--tombstones")?))
            }
            "--top-k" => {
                top_k = next_val(args, &mut i, "--top-k")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --top-k integer".to_owned())?;
            }
            "--max-per-url" => {
                max_per_url = next_val(args, &mut i, "--max-per-url")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --max-per-url integer".to_owned())?;
            }
            "--scope" => hard_scope = Some(next_val(args, &mut i, "--scope")?.to_owned()),
            "--prefer-scope" => {
                preferred_scope = Some(next_val(args, &mut i, "--prefer-scope")?.to_owned())
            }
            "--workspace-hints" => use_workspace_hints = true,
            "--workspace-code" => use_workspace_code = true,
            "--workspace-dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--budget-tokens" => {
                budget_tokens = Some(
                    next_val(args, &mut i, "--budget-tokens")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --budget-tokens integer".to_owned())?,
                );
            }
            "--passthrough" => passthrough = true,
            "--min-score" => {
                let raw = next_val(args, &mut i, "--min-score")?;
                let val: f64 = raw
                    .parse()
                    .map_err(|_| format!("invalid --min-score float '{raw}'"))?;
                let q16 = if val <= 1.0 {
                    (val.clamp(0.0, 1.0) * 65_536.0).round() as u32
                } else {
                    (val.clamp(0.0, 65_536.0)).round() as u32
                };
                min_score_q16 = Some(q16);
            }
            "--compact-context" => compact_context = true,
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?))
            }
            "--no-memory" => no_memory = true,
            "--l2" => {
                let raw = next_val(args, &mut i, "--l2")?;
                l2_mode = L2Mode::parse(raw).ok_or_else(|| {
                    format!("invalid --l2 mode '{raw}' (expected off, auto, or always)")
                })?;
            }
            "--l2-providers" => {
                let parsed = parse_provider_csv(next_val(args, &mut i, "--l2-providers")?);
                if !parsed.is_empty() {
                    l2_providers_opt = Some(parsed);
                }
            }
            "--l2-timeout-ms" => {
                l2_timeout_ms_opt = Some(
                    next_val(args, &mut i, "--l2-timeout-ms")?
                        .parse::<u64>()
                        .map_err(|_| "invalid --l2-timeout-ms integer".to_owned())?
                        .clamp(100, 30_000),
                );
            }
            "--l2-time-range" => {
                let raw = next_val(args, &mut i, "--l2-time-range")?;
                l2_time_range = L2TimeRange::parse(raw).ok_or_else(|| {
                    format!(
                        "invalid --l2-time-range '{raw}' (expected any, day, week, month, or year)"
                    )
                })?;
            }
            "--l2-json-url" => {
                l2_json_url_opt = Some(next_val(args, &mut i, "--l2-json-url")?.to_owned());
            }
            "--l2-cache-memory" => l2_cache_memory = true,
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'search'"));
            }
            q => {
                if let Some(existing) = &mut query {
                    existing.push(' ');
                    existing.push_str(q);
                } else {
                    query = Some(q.to_owned());
                }
            }
        }
        i += 1;
    }

    let query = query.ok_or_else(|| "missing <query> for 'seark search'".to_owned())?;
    if (!delta_paths.is_empty() || tombstones_path.is_some()) && base_paths.len() > 1 {
        return Err("--delta / --tombstones apply to a single base pack in --packs".to_owned());
    }

    let mut resolved_hints = None;
    if use_workspace_hints {
        let hints = resolve_workspace_hints(&workspace_dir)
            .map_err(|e| format!("failed to resolve workspace hints: {e}"))?;
        if preferred_scope.is_none() {
            preferred_scope.clone_from(&hints.preferred_scope);
        }
        resolved_hints = Some(hints);
    }

    let effective_store = store_dir.clone().unwrap_or_else(default_store_dir);
    let mut bundles = Vec::new();
    for (idx, bp) in base_paths.iter().enumerate() {
        let deltas_slice: &[PathBuf] = if idx == 0 { &delta_paths } else { &[] };
        let tb_ref = if idx == 0 {
            tombstones_path.as_deref()
        } else {
            None
        };
        if bp.is_file() || bp.extension().and_then(|e| e.to_str()) == Some("srk") {
            bundles.push(
                VerifiedPackBundle::open_fast_mount(bp, deltas_slice, tb_ref)
                    .map_err(|e| e.to_string())?,
            );
        } else if deltas_slice.is_empty()
            && tb_ref.is_none()
            && let Some(pack_id) = bp.to_str()
        {
            let mounted = open_store_pack_fast(&effective_store, pack_id).map_err(|e| {
                format!(
                    "pack '{pack_id}' not found as file or in store '{}' ({e}); run 'seark sync {pack_id}'",
                    effective_store.display()
                )
            })?;
            bundles.push(mounted.bundle);
        } else {
            bundles.push(
                VerifiedPackBundle::open_fast_mount(bp, deltas_slice, tb_ref)
                    .map_err(|e| e.to_string())?,
            );
        }
    }
    if base_paths.is_empty() || store_dir.is_some() {
        let store_mounted = load_store_bundles(&effective_store, resolved_hints.as_ref())?;
        for m in store_mounted {
            bundles.push(m.bundle);
        }
    }
    if use_workspace_code {
        let _ = sync_worktree_pack(
            &workspace_dir,
            &effective_store,
            &WorktreeSyncOptions::default(),
        )
        .map_err(|e| {
            format!(
                "failed to sync live worktree code '{}': {e}",
                workspace_dir.display()
            )
        })?;
        let ws_mounted = open_worktree_pack_fast(&workspace_dir, &effective_store, None)
            .map_err(|e| format!("failed to mount live worktree pack: {e}"))?;
        bundles.insert(0, ws_mounted.bundle);
    }
    let resolved_mem_path =
        resolve_default_memory_path(memory_path_opt.as_deref(), Some(workspace_dir.as_path()));
    let should_mount_l0 = !no_memory
        && (memory_path_opt.is_some()
            || l2_cache_memory
            || (base_paths.is_empty() && resolved_mem_path.is_file()));
    let mut loaded_l0 = if should_mount_l0 {
        Some(
            load_or_init_memory_store(&resolved_mem_path, "cli-search").map_err(|e| {
                format!(
                    "failed to load L0 memory '{}': {e}",
                    resolved_mem_path.display()
                )
            })?,
        )
    } else {
        None
    };
    let now_secs = current_epoch_secs();
    let has_live_l0 = loaded_l0
        .as_ref()
        .is_some_and(|m| m.stats(now_secs).live_entries > 0);

    let mut l2_cfg = L2RuntimeConfig::from_env_and_optional_toml(None);
    if let Some(ms) = l2_timeout_ms_opt {
        l2_cfg.timeout_ms = ms;
    }
    if let Some(url) = l2_json_url_opt {
        l2_cfg.set_custom_json_endpoint(url, None);
    }

    if bundles.is_empty() && !has_live_l0 && l2_mode == L2Mode::Off {
        return Err(format!(
            "no active packs found in '{}'; run 'seark registry list', 'seark sync rust-std', or pass '--l2 auto'",
            effective_store.display()
        ));
    }

    let mut mounts = Vec::with_capacity(bundles.len());
    for b in &bundles {
        mounts.push(mount_bundle_view(b)?);
    }

    let now_days = current_epoch_days();
    let params = SearchParams {
        query: query.clone(),
        top_k,
        max_per_url,
        now_epoch_days: now_days,
        hard_scope_tag: hard_scope,
        preferred_scope_tag: preferred_scope,
    };

    let l1_resp = if mounts.is_empty() {
        SearchResponse {
            hits: Vec::new(),
            live_candidate_count: 0,
            has_identifiers: false,
            should_fallback_to_l2: true,
            timings: SearchTimings::default(),
        }
    } else {
        search_packs_with_ranker(&mounts, &params, simd_search_kernels(), ranker_mode)
            .map_err(|e| e.to_string())?
    };

    let local_resp = if let Some(ref mem_store) = loaded_l0 {
        let l0_resp = mem_store
            .search(&params, now_secs)
            .map_err(|e| e.to_string())?;
        merge_l0_and_l1_responses(l0_resp, l1_resp, top_k, max_per_url)
    } else {
        l1_resp
    };

    let l2_rep = execute_l2_meta_search(
        &LiveL2JsonExecutor,
        &l2_cfg,
        l2_mode,
        l2_providers_opt.as_deref(),
        &query,
        top_k,
        l2_time_range,
        now_days,
        &local_resp,
    );
    if l2_rep.dispatched
        && l2_cache_memory
        && !l2_rep.fused_hits.is_empty()
        && let Some(ref mut mem_store) = loaded_l0
    {
        let _ = cache_l2_hits_into_l0_memory(mem_store, &l2_rep.fused_hits, now_secs, top_k);
        save_memory_store_atomic(&resolved_mem_path, mem_store)
            .map_err(|e| format!("failed to persist cached L2 findings to L0 memory: {e}"))?;
    }
    let resp = if l2_rep.dispatched {
        merge_local_and_l2_responses(local_resp, l2_rep.response, top_k, max_per_url)
    } else {
        local_resp
    };

    let packed = pack_search_hits(
        &resp,
        &BudgetPackConfig {
            budget_tokens,
            passthrough,
            min_score_q16,
            dedup_session: false,
        },
        None,
    );

    if compact_context && !json_output {
        if !packed.packed_context.is_empty() {
            print!("{}", packed.packed_context);
        }
        return Ok(());
    }

    if json_output {
        print!("{{\"query\":\"{}\",", escape_json(&query));
        print!(
            "\"has_identifiers\":{},\"live_candidates\":{},\"l2_fallback\":{},\"l2_mode\":\"{}\",\"l2_dispatched\":{},\"l2_gate_reason\":\"{}\",\"l2_providers_succeeded\":{},\"passthrough\":{},\"packed_tokens\":{},",
            resp.has_identifiers,
            resp.live_candidate_count,
            resp.should_fallback_to_l2,
            l2_mode.as_str(),
            l2_rep.dispatched,
            l2_rep.gate.reason,
            l2_rep.providers_succeeded,
            packed.passthrough_triggered,
            packed.packed_tokens,
        );
        if let Some(ref hints) = resolved_hints {
            let suggested: Vec<String> = hints
                .suggested_packs
                .iter()
                .map(|s| format!("\"{}\"", escape_json(s)))
                .collect();
            print!("\"suggested_packs\":[{}],", suggested.join(","));
        }
        print!(
            "\"timings_us\":{{\"stage1\":{},\"stage2\":{},\"stage3\":{},\"total\":{}}},",
            resp.timings.stage1_us,
            resp.timings.stage2_us,
            resp.timings.stage3_us,
            resp.timings.total_us
        );
        print!(
            "\"packed_context\":\"{}\",\"hits\":[",
            escape_json(&packed.packed_context)
        );
        for (idx, ph) in packed.hits.iter().enumerate() {
            let h = &ph.hit;
            if idx > 0 {
                print!(",");
            }
            let full_url = if h.meta.anchor.is_empty() {
                h.meta.url.clone()
            } else {
                format!("{}#{}", h.meta.url, h.meta.anchor)
            };
            let tier = if is_l0_memory_hit(h) {
                "l0_memory"
            } else if is_l2_web_hit(h) {
                "l2_web_json"
            } else if is_workspace_code_url(&h.meta.url) {
                "workspace_code"
            } else {
                "l1_pack"
            };
            print!(
                "{{\"rank\":{},\"source_tier\":\"{}\",\"score_q16\":{},\"dense_q16\":{},\"sparse_q16\":{},\"ident_q16\":{},\"fresh_q16\":{},\"url\":\"{}\",\"title\":\"{}\",\"doc_type\":\"{}\",\"scope_tag\":\"{}\"",
                idx + 1,
                tier,
                h.score_q16.raw(),
                h.dense_q16.raw(),
                h.sparse_q16.raw(),
                h.ident_q16.raw(),
                h.fresh_q16.raw(),
                escape_json(&full_url),
                escape_json(&h.meta.title),
                escape_json(&h.meta.doc_type),
                escape_json(&h.meta.scope_tag),
            );
            if let Some(ref body) = ph.trimmed_body {
                print!(",\"body\":\"{}\"", escape_json(body));
            }
            print!("}}");
        }
        println!("]}}");
    } else {
        println!(
            "QUERY: \"{}\" (ident_mode={}, candidates={}, l2_fallback={}, l2_mode={}, l2_dispatched={} [{}], passthrough={}, packed_tokens={}, total={:.3} ms [s1={}us s2={}us s3={}us])",
            query,
            resp.has_identifiers,
            resp.live_candidate_count,
            resp.should_fallback_to_l2,
            l2_mode.as_str(),
            l2_rep.dispatched,
            l2_rep.gate.reason,
            packed.passthrough_triggered,
            packed.packed_tokens,
            (resp.timings.total_us as f64) / 1000.0,
            resp.timings.stage1_us,
            resp.timings.stage2_us,
            resp.timings.stage3_us,
        );
        if let Some(ref hints) = resolved_hints {
            println!(
                "  workspace_hints: suggested_packs={:?}, preferred_scope={:?}, detected_packages={}",
                hints.suggested_packs,
                hints.preferred_scope,
                hints.detected_packages.len()
            );
        }
        for (idx, ph) in packed.hits.iter().enumerate() {
            let h = &ph.hit;
            let full_url = if h.meta.anchor.is_empty() {
                h.meta.url.clone()
            } else {
                format!("{}#{}", h.meta.url, h.meta.anchor)
            };
            let tier_badge = if is_l0_memory_hit(h) {
                "[L0-MEM] "
            } else if is_l2_web_hit(h) {
                "[L2-WEB] "
            } else if is_workspace_code_url(&h.meta.url) {
                "[WS-CODE] "
            } else {
                ""
            };
            println!(
                "  [{}] {}score={:.4} (q16={} | d={} sp={} id={} fr={}) {} [{}]",
                idx + 1,
                tier_badge,
                (h.score_q16.raw() as f64) / 65_536.0,
                h.score_q16.raw(),
                h.dense_q16.raw(),
                h.sparse_q16.raw(),
                h.ident_q16.raw(),
                h.fresh_q16.raw(),
                h.meta.title,
                h.meta.doc_type,
            );
            println!("      {full_url}");
            if let Some(ref body) = ph.trimmed_body {
                let preview: String = body
                    .lines()
                    .take(2)
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(140)
                    .collect();
                println!("      snippet: {preview}");
            }
        }
    }
    Ok(())
}

fn cmd_pack_reindex(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'pack reindex'"));
            }
            p => {
                if in_path.is_some() {
                    return Err("only one <in.srk> positional argument is allowed".to_owned());
                }
                in_path = Some(PathBuf::from(p));
            }
        }
        i += 1;
    }

    let in_path = in_path.ok_or_else(|| "missing required <in.srk>".to_owned())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <out.srk>".to_owned())?;

    let t0 = std::time::Instant::now();
    let raw_bytes =
        fs::read(&in_path).map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;
    let view =
        SrkView::parse(&raw_bytes).map_err(|e| format!("input SRK verification failed: {e}"))?;
    let hdr = view.header();
    let num_docs = hdr.num_docs;

    let meta_sec = view
        .section_slice(SectionKind::CompactMetadata)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "input .srk lacks CompactMetadata section".to_owned())?;
    let body_sec = view
        .section_slice(SectionKind::BodyChunks)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "input .srk lacks BodyChunks section (full_text required)".to_owned())?;
    let meta_view = MetaSectionView::parse(meta_sec).map_err(|e| e.to_string())?;

    let mut metas = Vec::with_capacity(num_docs as usize);
    let mut bodies = Vec::with_capacity(num_docs as usize);
    for doc_id in 0..num_docs {
        metas.push(
            meta_view
                .decode_doc_meta(doc_id)
                .map_err(|e| format!("failed to decode meta doc {doc_id}: {e}"))?,
        );
        bodies.push(
            decode_body_chunk(body_sec, doc_id)
                .map_err(|e| format!("failed to decode body doc {doc_id}: {e}"))?,
        );
    }

    let fields: Vec<DocSparseFields<'_>> = metas
        .iter()
        .zip(bodies.iter())
        .map(|(m, b)| DocSparseFields {
            title: &m.title,
            anchor: &m.anchor,
            breadcrumb: &m.breadcrumb,
            body: b,
        })
        .collect();
    let sparse_docs = tokenize_bm25f_corpus(&fields);
    let sparse_payload = build_sparse_section(&sparse_docs);

    let mut sections = Vec::new();
    for entry in view.sections() {
        if entry.kind == SectionKind::SparseInverted {
            sections.push(SrkSectionInput {
                kind: SectionKind::SparseInverted,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: sparse_payload.clone(),
            });
        } else if let Some(sl) = view.section_slice(entry.kind).map_err(|e| e.to_string())? {
            sections.push(SrkSectionInput {
                kind: entry.kind,
                flags: entry.flags,
                elem_count: entry.elem_count,
                payload: sl.as_bytes().to_vec(),
            });
        }
    }

    let srk_bytes = SrkBuilder::build_pack(
        &SrkPackMeta {
            flags: hdr.flags,
            num_docs: hdr.num_docs,
            dense_dim: hdr.dense_dim,
            dense_quant: hdr.dense_quant,
            model_id_hash: hdr.model_id_hash,
            generation_id: hdr.generation_id,
            pack_id_hash: hdr.pack_id_hash,
        },
        sections,
    )
    .map_err(|e| format!("failed to rebuild reindexed SRK: {e}"))?;

    let _ = SrkView::parse(&srk_bytes)
        .map_err(|e| format!("reindexed SRK self-verification failed: {e}"))?;
    write_file_with_parents(&out_path, &srk_bytes)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if json_output {
        println!(
            "{{\"docs\":{},\"bytes\":{},\"elapsed_ms\":{:.2},\"out\":\"{}\"}}",
            num_docs,
            srk_bytes.len(),
            elapsed_ms,
            escape_json(&out_path.display().to_string())
        );
    } else {
        println!(
            "REINDEXED BM25F+ '{}' -> '{}' (docs={}, bytes={}, elapsed={:.2} ms)",
            in_path.display(),
            out_path.display(),
            num_docs,
            srk_bytes.len(),
            elapsed_ms
        );
    }
    Ok(())
}

fn build_scale_benchmark_srk(
    docs: &[eval_bench::ScaleDocSpec],
    dense_dim: u16,
    now_days: u16,
) -> Result<Vec<u8>, String> {
    let num_docs =
        u32::try_from(docs.len()).map_err(|_| "scale doc count exceeds u32::MAX".to_owned())?;
    let dim_usize = usize::from(dense_dim);
    let coarse_stride = dim_usize / 8;
    let flags = SrkFlags::from_bits(SrkFlags::UNIT_NORM_DENSE | SrkFlags::HAS_BODY_CHUNKS)
        .ok_or_else(|| "invalid SrkFlags".to_owned())?;

    let tombstone_payload =
        encode_tombstone_bitset(num_docs, &[]).map_err(|e| format!("tombstone err: {e}"))?;

    let mut ident_texts = Vec::with_capacity(docs.len());
    let mut bm25f_fields = Vec::with_capacity(docs.len());
    let mut meta_inputs = Vec::with_capacity(docs.len());
    let mut body_refs = Vec::with_capacity(docs.len());

    for d in docs {
        ident_texts.push(format!("{} {} {}", d.title, d.breadcrumb, d.body_text));
        bm25f_fields.push(DocSparseFields {
            title: &d.title,
            anchor: &d.anchor,
            breadcrumb: &d.breadcrumb,
            body: &d.body_text,
        });
        meta_inputs.push(DocMetaInput {
            url: d.url.clone(),
            anchor: d.anchor.clone(),
            title: d.title.clone(),
            breadcrumb: d.breadcrumb.clone(),
            doc_type: d.doc_type.to_owned(),
            updated_epoch_days: now_days,
            scope_tag: "scale-bench".to_owned(),
        });
        body_refs.push(d.body_text.as_str());
    }

    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);
    let mut dense_coarse_payload = Vec::with_capacity(docs.len() * coarse_stride);
    let batch = ident_texts.len().div_ceil(n_threads.max(1));
    let parts: Vec<Vec<u8>> = std::thread::scope(|s| {
        let handles: Vec<_> = ident_texts
            .chunks(batch)
            .map(|slice| {
                s.spawn(move || {
                    let mut buf = Vec::with_capacity(slice.len() * coarse_stride);
                    for txt in slice {
                        let emb = encode_text_dense_f32(txt, dim_usize);
                        buf.extend_from_slice(&pack_binary1b_from_f32(&emb));
                    }
                    buf
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    for p in parts {
        dense_coarse_payload.extend_from_slice(&p);
    }

    let sparse_docs = tokenize_bm25f_corpus(&bm25f_fields);
    let sparse_payload = build_sparse_section(&sparse_docs);
    let ident_refs: Vec<&str> = ident_texts.iter().map(String::as_str).collect();
    let (ident_elem_count, ident_payload) = build_ident_section(&ident_refs);
    let meta_payload = build_metadata_section(&meta_inputs);
    let body_payload = build_body_section(&body_refs);

    SrkBuilder::build_pack(
        &SrkPackMeta {
            flags,
            num_docs,
            dense_dim,
            dense_quant: DenseQuant::Binary1b,
            model_id_hash: xxh3_64(DEFAULT_MODEL_ID.as_bytes()),
            generation_id: 0,
            pack_id_hash: xxh3_64(b"scale-multilingual-bench"),
        },
        vec![
            SrkSectionInput {
                kind: SectionKind::TombstoneBitset,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: tombstone_payload,
            },
            SrkSectionInput {
                kind: SectionKind::DenseCoarse,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: dense_coarse_payload,
            },
            SrkSectionInput {
                kind: SectionKind::SparseInverted,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: sparse_payload,
            },
            SrkSectionInput {
                kind: SectionKind::IdentifierInverted,
                flags: 0,
                elem_count: ident_elem_count,
                payload: ident_payload,
            },
            SrkSectionInput {
                kind: SectionKind::CompactMetadata,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: meta_payload,
            },
            SrkSectionInput {
                kind: SectionKind::BodyChunks,
                flags: 0,
                elem_count: u64::from(num_docs),
                payload: body_payload,
            },
        ],
    )
    .map_err(|e| format!("failed to build scale benchmark SRK: {e}"))
}

fn extract_live_docs_for_reference_bm25(
    mount: &PackMount<'_>,
) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for srk in &mount.generations {
        let hdr = srk.header();
        let gen_id = hdr.generation_id;
        let Some(meta_sec) = srk
            .section_slice(SectionKind::CompactMetadata)
            .map_err(|e| e.to_string())?
        else {
            continue;
        };
        let body_sec_opt = srk
            .section_slice(SectionKind::BodyChunks)
            .map_err(|e| e.to_string())?;
        let mv = MetaSectionView::parse(meta_sec).map_err(|e| e.to_string())?;
        for doc_id in 0..hdr.num_docs {
            if mount.tombstones.is_deleted(seark_core::tombstone::DocRef {
                gen_id,
                local_doc_id: doc_id,
            }) {
                continue;
            }
            let meta = mv.decode_doc_meta(doc_id).map_err(|e| e.to_string())?;
            let body = if let Some(bsec) = body_sec_opt {
                decode_body_chunk(bsec, doc_id).map_err(|e| e.to_string())?
            } else {
                String::new()
            };
            let full_url = if meta.anchor.is_empty() {
                meta.url.clone()
            } else {
                format!("{}#{}", meta.url, meta.anchor)
            };
            let flat_text = format!(
                "{} {} {} {}",
                meta.title, meta.anchor, meta.breadcrumb, body
            );
            out.push((full_url, flat_text));
        }
    }
    Ok(out)
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut base_path: Option<PathBuf> = None;
    let mut delta_paths: Vec<PathBuf> = Vec::new();
    let mut tombstones_path: Option<PathBuf> = None;
    let mut iters: usize = 3;
    let mut ranker_mode = RankerMode::Hybrid;
    let mut suite_name = String::from("en28");
    let mut compare_bm25 = false;
    let mut scale_docs_opt: Option<usize> = None;
    let mut scale_dense_dim: u16 = 128;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--delta" => delta_paths.push(PathBuf::from(next_val(args, &mut i, "--delta")?)),
            "--tombstones" => {
                tombstones_path = Some(PathBuf::from(next_val(args, &mut i, "--tombstones")?))
            }
            "--iters" => {
                iters = next_val(args, &mut i, "--iters")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --iters integer".to_owned())?
                    .max(1);
            }
            "--ranker" => {
                let raw = next_val(args, &mut i, "--ranker")?;
                ranker_mode = RankerMode::parse(raw)
                    .ok_or_else(|| format!("invalid --ranker '{raw}' (expected hybrid or bm25)"))?;
            }
            "--suite" => {
                suite_name = next_val(args, &mut i, "--suite")?.to_owned();
            }
            "--compare-bm25" => compare_bm25 = true,
            "--scale-docs" => {
                scale_docs_opt = Some(
                    next_val(args, &mut i, "--scale-docs")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --scale-docs integer".to_owned())?
                        .max(200),
                );
            }
            "--dense-dim" => {
                scale_dense_dim = next_val(args, &mut i, "--dense-dim")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --dense-dim integer".to_owned())?;
                if !(64..=4096).contains(&scale_dense_dim) || !scale_dense_dim.is_multiple_of(64) {
                    return Err("--dense-dim must be a multiple of 64 in 64..=4096".to_owned());
                }
            }
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'bench'"));
            }
            path => {
                if base_path.is_some() {
                    return Err("only one base .srk positional argument is allowed".to_owned());
                }
                base_path = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let now_days = current_epoch_days();
    let mut temp_scale_file: Option<PathBuf> = None;
    let mut scale_build_ms: Option<f64> = None;

    let (effective_base_path, base_suite) = if let Some(n_docs) = scale_docs_opt {
        let t_build = std::time::Instant::now();
        let (docs, scale_queries) = eval_bench::generate_multilingual_scale_corpus(n_docs);
        let srk_bytes = build_scale_benchmark_srk(&docs, scale_dense_dim, now_days)?;
        let tmp_path = env::temp_dir().join(format!(
            "seark-scale-bench-{}-{}.srk",
            n_docs,
            std::process::id()
        ));
        fs::write(&tmp_path, &srk_bytes)
            .map_err(|e| format!("failed to write temporary scale .srk: {e}"))?;
        scale_build_ms = Some(t_build.elapsed().as_secs_f64() * 1000.0);
        temp_scale_file = Some(tmp_path.clone());
        (tmp_path, scale_queries)
    } else {
        let bp = base_path.ok_or_else(|| {
            "missing required <base.srk> path (or pass --scale-docs <N>)".to_owned()
        })?;
        let suite = match suite_name.as_str() {
            "en28" | "canonical" => eval_bench::canonical_rust_stdlib_queries(),
            "multilingual40" | "multilingual" | "all" => {
                eval_bench::multilingual_rust_stdlib_queries()
            }
            other => {
                return Err(format!(
                    "unknown --suite '{other}' (expected en28 or multilingual40)"
                ));
            }
        };
        (bp, suite)
    };

    let pack_bytes = fs::metadata(&effective_base_path)
        .map(|m| m.len())
        .unwrap_or(0);

    let result = (|| -> Result<(), String> {
        let bundle = VerifiedPackBundle::open_fast_mount(
            &effective_base_path,
            &delta_paths,
            tombstones_path.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        let mount = mount_bundle_view(&bundle)?;
        let mounts = [mount];
        let kernels = simd_search_kernels();

        let mut expanded_suite = Vec::with_capacity(base_suite.len() * iters);
        for _ in 0..iters {
            expanded_suite.extend_from_slice(&base_suite);
        }

        let run_seark_mode = |mode: RankerMode| -> eval_bench::EvalMetrics {
            let warm_params = SearchParams {
                query: base_suite[0].query.to_owned(),
                top_k: 10,
                max_per_url: 2,
                now_epoch_days: now_days,
                hard_scope_tag: None,
                preferred_scope_tag: None,
            };
            let _ = search_packs_with_ranker(&mounts, &warm_params, kernels, mode);

            eval_bench::compute_eval_metrics(&expanded_suite, |q| {
                let params = SearchParams {
                    query: q.to_owned(),
                    top_k: 10,
                    max_per_url: 2,
                    now_epoch_days: now_days,
                    hard_scope_tag: None,
                    preferred_scope_tag: None,
                };
                match search_packs_with_ranker(&mounts, &params, kernels, mode) {
                    Ok(resp) => resp
                        .hits
                        .into_iter()
                        .map(|h| {
                            if h.meta.anchor.is_empty() {
                                h.meta.url
                            } else {
                                format!("{}#{}", h.meta.url, h.meta.anchor)
                            }
                        })
                        .collect(),
                    Err(_) => Vec::new(),
                }
            })
        };

        let rep = bundle.report();
        let bytes_per_doc = if rep.live_docs > 0 {
            (pack_bytes as f64) / (rep.live_docs as f64)
        } else {
            0.0
        };
        let pack_mib = (pack_bytes as f64) / (1024.0 * 1024.0);

        if compare_bm25 {
            let live_docs = extract_live_docs_for_reference_bm25(&mounts[0])?;
            let okapi = eval_bench::ReferenceOkapiBm25Index::build(&live_docs);
            let _ = okapi.search_top_k(base_suite[0].query, 10, 2);
            let m_okapi =
                eval_bench::compute_eval_metrics(&expanded_suite, |q| okapi.search_top_k(q, 10, 2));
            let m_bm25 = run_seark_mode(RankerMode::Bm25);
            let m_hybrid = run_seark_mode(RankerMode::Hybrid);

            let fmt_json_m = |m: &eval_bench::EvalMetrics| -> String {
                format!(
                    "{{\"queries\":{},\"hit_at_1\":{:.4},\"hit_at_3\":{:.4},\"hit_at_5\":{:.4},\"mrr_at_10\":{:.4},\"ndcg_at_10\":{:.4},\"p50_us\":{},\"p95_us\":{},\"p99_us\":{},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"p99_ms\":{:.3}}}",
                    m.total_queries,
                    m.hit_at_1,
                    m.hit_at_3,
                    m.hit_at_5,
                    m.mrr_at_10,
                    m.ndcg_at_10,
                    m.p50_us,
                    m.p95_us,
                    m.p99_us,
                    m.p50_ms,
                    m.p95_ms,
                    m.p99_ms,
                )
            };

            if json_output {
                println!(
                    "{{\"live_docs\":{},\"pack_bytes\":{},\"pack_mib\":{:.2},\"bytes_per_doc\":{:.1},\"scale_build_ms\":{:.2},\"mount_verify_us\":{},\"mount_verify_ms\":{:.3},\"okapi_bm25_ref\":{},\"seark_bm25\":{},\"seark_hybrid\":{}}}",
                    rep.live_docs,
                    pack_bytes,
                    pack_mib,
                    bytes_per_doc,
                    scale_build_ms.unwrap_or(0.0),
                    rep.elapsed_micros,
                    (rep.elapsed_micros as f64) / 1000.0,
                    fmt_json_m(&m_okapi),
                    fmt_json_m(&m_bm25),
                    fmt_json_m(&m_hybrid),
                );
            } else {
                println!(
                    "BENCH HEAD-TO-HEAD (live_docs={}, size={:.2} MiB [{:.1} B/doc], build={:.1} ms, mount_verify={} us [{:.3} ms]):",
                    rep.live_docs,
                    pack_mib,
                    bytes_per_doc,
                    scale_build_ms.unwrap_or(0.0),
                    rep.elapsed_micros,
                    (rep.elapsed_micros as f64) / 1000.0,
                );
                println!(
                    "  [1] okapi_bm25_ref (f64 k1=1.2 b=0.75) : {}",
                    eval_bench::format_metrics_report(&m_okapi)
                );
                println!(
                    "  [2] seark --ranker bm25   (Zero-Copy)  : {}",
                    eval_bench::format_metrics_report(&m_bm25)
                );
                println!(
                    "  [3] seark --ranker hybrid (2-Stage)    : {}",
                    eval_bench::format_metrics_report(&m_hybrid)
                );
            }
        } else {
            let metrics = run_seark_mode(ranker_mode);
            if json_output {
                println!(
                    "{{\"ranker\":\"{}\",\"live_docs\":{},\"pack_bytes\":{},\"pack_mib\":{:.2},\"bytes_per_doc\":{:.1},\"mount_verify_ms\":{:.3},\"queries\":{},\"hit_at_1\":{:.4},\"hit_at_3\":{:.4},\"hit_at_5\":{:.4},\"mrr_at_10\":{:.4},\"ndcg_at_10\":{:.4},\"p50_us\":{},\"p95_us\":{},\"p99_us\":{},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"p99_ms\":{:.3}}}",
                    ranker_mode.as_str(),
                    rep.live_docs,
                    pack_bytes,
                    pack_mib,
                    bytes_per_doc,
                    (rep.elapsed_micros as f64) / 1000.0,
                    metrics.total_queries,
                    metrics.hit_at_1,
                    metrics.hit_at_3,
                    metrics.hit_at_5,
                    metrics.mrr_at_10,
                    metrics.ndcg_at_10,
                    metrics.p50_us,
                    metrics.p95_us,
                    metrics.p99_us,
                    metrics.p50_ms,
                    metrics.p95_ms,
                    metrics.p99_ms,
                );
            } else {
                println!(
                    "BENCH OK (ranker={}, live_docs={}, size={:.2} MiB [{:.1} B/doc], mount_verify={:.3} ms): {}",
                    ranker_mode.as_str(),
                    rep.live_docs,
                    pack_mib,
                    bytes_per_doc,
                    (rep.elapsed_micros as f64) / 1000.0,
                    eval_bench::format_metrics_report(&metrics)
                );
            }
        }
        Ok(())
    })();

    if let Some(tmp) = temp_scale_file {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn load_store_bundles(
    store_dir: &Path,
    hints: Option<&seark_io::workspace_hints::WorkspaceHints>,
) -> Result<Vec<seark_io::registry::MountedStorePack>, String> {
    if let Some(h) = hints
        && !h.suggested_packs.is_empty()
    {
        let mut selected = Vec::new();
        for id in &h.suggested_packs {
            if let Ok(m) = open_store_pack_fast(store_dir, id) {
                selected.push(m);
            }
        }
        if !selected.is_empty() {
            return Ok(selected);
        }
    }
    list_store_packs_fast(store_dir).map_err(|e| e.to_string())
}

fn cmd_pack_compact(args: &[String]) -> Result<(), String> {
    let mut base_path: Option<PathBuf> = None;
    let mut delta_paths: Vec<PathBuf> = Vec::new();
    let mut tombstones_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut if_needed = false;
    let mut dedup_latest = true;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--delta" => delta_paths.push(PathBuf::from(next_val(args, &mut i, "--delta")?)),
            "--tombstones" => {
                tombstones_path = Some(PathBuf::from(next_val(args, &mut i, "--tombstones")?))
            }
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--if-needed" => if_needed = true,
            "--no-upsert-dedup" => dedup_latest = false,
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'pack compact'"));
            }
            p => {
                if base_path.is_some() {
                    return Err("only one <base.srk> positional argument is allowed".to_owned());
                }
                base_path = Some(PathBuf::from(p));
            }
        }
        i += 1;
    }

    let base_path = base_path.ok_or_else(|| "missing required <base.srk>".to_owned())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <new_base.srk>".to_owned())?;

    let bundle =
        VerifiedPackBundle::open_and_verify(&base_path, &delta_paths, tombstones_path.as_deref())
            .map_err(|e| e.to_string())?;
    if if_needed && !bundle.report().compaction_needed {
        if json_output {
            println!(
                "{{\"compacted\":false,\"reason\":\"below_15_percent_threshold\",\"live_docs\":{}}}",
                bundle.report().live_docs
            );
        } else {
            println!(
                "SKIPPED: compaction_needed=false (live_docs={}, deleted_docs={}, delta_docs={})",
                bundle.report().live_docs,
                bundle.report().deleted_docs,
                bundle.report().delta_docs
            );
        }
        return Ok(());
    }

    let mount = mount_bundle_view(&bundle)?;
    let out = compact_pack_mount(
        &mount,
        &CompactionOptions {
            dedup_latest_url_anchor: dedup_latest,
        },
    )
    .map_err(|e| e.to_string())?;
    write_file_with_parents(&out_path, &out.srk_bytes)?;

    if json_output {
        println!(
            "{{\"compacted\":true,\"old_base_docs\":{},\"old_delta_docs\":{},\"old_deleted_docs\":{},\"superseded_upserts\":{},\"new_base_docs\":{},\"bytes_written\":{}}}",
            out.stats.old_base_docs,
            out.stats.old_delta_docs,
            out.stats.old_deleted_docs,
            out.stats.superseded_upserts,
            out.stats.new_base_docs,
            out.stats.bytes_written,
        );
    } else {
        println!(
            "COMPACTED {} (old_base={}, old_delta={}, deleted={}, upserted={}, new_base={}, bytes={})",
            out_path.display(),
            out.stats.old_base_docs,
            out.stats.old_delta_docs,
            out.stats.old_deleted_docs,
            out.stats.superseded_upserts,
            out.stats.new_base_docs,
            out.stats.bytes_written,
        );
    }
    Ok(())
}

fn cmd_pack_upsert_tombstones(args: &[String]) -> Result<(), String> {
    let mut base_path: Option<PathBuf> = None;
    let mut delta_paths: Vec<PathBuf> = Vec::new();
    let mut tombstones_path: Option<PathBuf> = None;
    let mut seq: u64 = 1;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--delta" => delta_paths.push(PathBuf::from(next_val(args, &mut i, "--delta")?)),
            "--tombstones" => {
                tombstones_path = Some(PathBuf::from(next_val(args, &mut i, "--tombstones")?))
            }
            "--seq" => {
                seq = next_val(args, &mut i, "--seq")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seq integer".to_owned())?;
            }
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            arg if arg.starts_with('-') => {
                return Err(format!(
                    "unknown option '{arg}' for 'pack upsert-tombstones'"
                ));
            }
            p => {
                if base_path.is_some() {
                    return Err("only one <base.srk> positional argument is allowed".to_owned());
                }
                base_path = Some(PathBuf::from(p));
            }
        }
        i += 1;
    }

    let base_path = base_path.ok_or_else(|| "missing required <base.srk>".to_owned())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <tombstones.bin>".to_owned())?;
    let bundle =
        VerifiedPackBundle::open_fast_mount(&base_path, &delta_paths, tombstones_path.as_deref())
            .map_err(|e| e.to_string())?;
    let mount = mount_bundle_view(&bundle)?;
    let tb_bytes = build_upsert_tombstones(&mount, seq).map_err(|e| e.to_string())?;
    write_file_with_parents(&out_path, &tb_bytes)?;
    println!(
        "built upsert tombstones {} (seq={seq}, bytes={})",
        out_path.display(),
        tb_bytes.len()
    );
    Ok(())
}

fn cmd_pack_sign_catalog(args: &[String]) -> Result<(), String> {
    let mut seed_hex: Option<String> = None;
    let mut key_id_str = String::from("SEARK001");
    let mut comment = String::from("seark-registry");
    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed-hex" => seed_hex = Some(next_val(args, &mut i, "--seed-hex")?.to_owned()),
            "--key-id" => key_id_str = next_val(args, &mut i, "--key-id")?.to_owned(),
            "--comment" => comment = next_val(args, &mut i, "--comment")?.to_owned(),
            "--in" => in_path = Some(PathBuf::from(next_val(args, &mut i, "--in")?)),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            other => return Err(format!("unknown option '{other}' for 'pack sign-catalog'")),
        }
        i += 1;
    }

    let seed_hex = seed_hex.ok_or_else(|| "missing --seed-hex <64hex>".to_owned())?;
    let seed = parse_hex_32(&seed_hex)?;
    if key_id_str.len() != 8 {
        return Err("--key-id must be exactly 8 ASCII bytes".to_owned());
    }
    let mut key_id = [0u8; 8];
    key_id.copy_from_slice(key_id_str.as_bytes());

    let in_path = in_path.ok_or_else(|| "missing --in <catalog.toml>".to_owned())?;
    let out_path = out_path.ok_or_else(|| "missing --out <catalog.toml.minisig>".to_owned())?;
    let catalog_bytes =
        fs::read(&in_path).map_err(|e| format!("failed to read '{}': {e}", in_path.display()))?;

    let minisig = sign_minisign(&seed, key_id, &catalog_bytes, &comment);
    write_file_with_parents(&out_path, minisig.as_bytes())?;

    let pk = MinisignPublicKey {
        key_id: Some(key_id),
        public_key: ed25519_public_key_from_seed(&seed),
    };
    println!(
        "signed {} -> {} (pubkey={})",
        in_path.display(),
        out_path.display(),
        pk.to_minisign_base64()
    );
    Ok(())
}

fn parse_hex_32(s: &str) -> Result<[u8; 32], String> {
    let t = s.trim();
    if t.len() != 64 {
        return Err("seed must be exactly 64 hex characters".to_owned());
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&t[2 * i..2 * i + 2], 16)
            .map_err(|_| "invalid hex digit in --seed-hex".to_owned())?;
    }
    Ok(out)
}

fn resolve_effective_pubkey(
    registry: &str,
    explicit_pubkey: Option<String>,
    require_signature: bool,
    allow_unsigned: bool,
) -> (Option<String>, bool) {
    if allow_unsigned {
        return (None, false);
    }
    if explicit_pubkey.is_some() {
        return (explicit_pubkey, true);
    }
    if registry.trim_end_matches('/') == DEFAULT_REGISTRY_URL {
        return (Some(DEFAULT_REGISTRY_PUBKEY.to_owned()), true);
    }
    (None, require_signature)
}

fn cmd_registry(args: &[String]) -> Result<(), String> {
    let slice = if args.first().map(String::as_str) == Some("list") {
        &args[1..]
    } else {
        args
    };
    let mut registry: Option<String> = None;
    let mut store_dir: Option<PathBuf> = None;
    let mut trusted_pubkey: Option<String> = None;
    let mut require_signature = false;
    let mut allow_unsigned = false;
    let mut json_output = false;

    let mut i = 0;
    while i < slice.len() {
        match slice[i].as_str() {
            "--registry" => registry = Some(next_val(slice, &mut i, "--registry")?.to_owned()),
            "--store" => store_dir = Some(PathBuf::from(next_val(slice, &mut i, "--store")?)),
            "--pubkey" => trusted_pubkey = Some(next_val(slice, &mut i, "--pubkey")?.to_owned()),
            "--require-signature" => require_signature = true,
            "--allow-unsigned" => allow_unsigned = true,
            "--json" => json_output = true,
            other => {
                return Err(format!(
                    "unknown option '{other}' for 'registry list' (usage: seark registry [list] [options])"
                ));
            }
        }
        i += 1;
    }

    let registry = resolve_registry_location(registry.as_deref());
    let store_dir = store_dir.unwrap_or_else(default_store_dir);
    let (pubkey, req_sig) =
        resolve_effective_pubkey(&registry, trusted_pubkey, require_signature, allow_unsigned);

    let (catalog, listings) = if registry.starts_with("http://") || registry.starts_with("https://")
    {
        let mut src = HttpRegistrySource::new(&registry);
        list_remote_registry_packs(&mut src, Some(&store_dir), pubkey.as_deref(), req_sig)
            .map_err(|e| e.to_string())?
    } else {
        let mut src = LocalDirRegistrySource::new(&registry);
        list_remote_registry_packs(&mut src, Some(&store_dir), pubkey.as_deref(), req_sig)
            .map_err(|e| e.to_string())?
    };

    if json_output {
        print!(
            "{{\"registry\":\"{}\",\"registry_name\":\"{}\",\"catalog_epoch\":{},\"store\":\"{}\",\"packs\":[",
            escape_json(&registry),
            escape_json(&catalog.registry_name),
            catalog.catalog_epoch,
            escape_json(&store_dir.to_string_lossy()),
        );
        for (idx, item) in listings.iter().enumerate() {
            if idx > 0 {
                print!(",");
            }
            let local_str = match &item.local_active_rev {
                Some(r) => format!("\"{}\"", escape_json(r)),
                None => "null".to_owned(),
            };
            print!(
                "{{\"pack_id\":\"{}\",\"channel\":\"{}\",\"latest_rev\":\"{}\",\"local_active_rev\":{},\"status\":\"{}\",\"description\":\"{}\"}}",
                escape_json(&item.pack_id),
                escape_json(&item.channel),
                escape_json(&item.latest_rev),
                local_str,
                item.status,
                escape_json(&item.description),
            );
        }
        println!("]}}");
    } else {
        println!(
            "REGISTRY {} (name={}, epoch={}, signed={}, store={})",
            registry,
            catalog.registry_name,
            catalog.catalog_epoch,
            pubkey.is_some(),
            store_dir.display()
        );
        for item in &listings {
            let rev_short = if item.latest_rev.len() > 12 {
                &item.latest_rev[..12]
            } else {
                item.latest_rev.as_str()
            };
            if item.description.is_empty() {
                println!(
                    "  - {:<16} [{}] rev={} status={}",
                    item.pack_id, item.channel, rev_short, item.status
                );
            } else {
                println!(
                    "  - {:<16} [{}] rev={} status={} — {}",
                    item.pack_id, item.channel, rev_short, item.status, item.description
                );
            }
        }
    }
    Ok(())
}

fn cmd_sync(args: &[String]) -> Result<(), String> {
    let mut registry: Option<String> = None;
    let mut store_dir: Option<PathBuf> = None;
    let mut requested_packs: Vec<String> = Vec::new();
    let mut trusted_pubkey: Option<String> = None;
    let mut require_signature = false;
    let mut allow_unsigned = false;
    let mut auto_compact = false;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--registry" => registry = Some(next_val(args, &mut i, "--registry")?.to_owned()),
            "--store" => store_dir = Some(PathBuf::from(next_val(args, &mut i, "--store")?)),
            "--pack" | "--packs" => {
                for p in next_val(args, &mut i, "--pack")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                {
                    requested_packs.push(p.trim().to_owned());
                }
            }
            "--pubkey" => trusted_pubkey = Some(next_val(args, &mut i, "--pubkey")?.to_owned()),
            "--require-signature" => require_signature = true,
            "--allow-unsigned" => allow_unsigned = true,
            "--auto-compact" => auto_compact = true,
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'sync'"));
            }
            positional_pack => {
                for p in positional_pack.split(',').filter(|s| !s.trim().is_empty()) {
                    requested_packs.push(p.trim().to_owned());
                }
            }
        }
        i += 1;
    }

    let registry = resolve_registry_location(registry.as_deref());
    let store_dir = store_dir.unwrap_or_else(default_store_dir);
    let (trusted_pubkey, require_signature) =
        resolve_effective_pubkey(&registry, trusted_pubkey, require_signature, allow_unsigned);

    let opts = SyncOptions {
        requested_packs,
        trusted_pubkey,
        require_signature,
        auto_compact,
    };

    let outcomes = if registry.starts_with("http://") || registry.starts_with("https://") {
        let mut src = HttpRegistrySource::new(&registry);
        sync_registry_packs(&mut src, &store_dir, &opts).map_err(|e| e.to_string())?
    } else {
        let mut src = LocalDirRegistrySource::new(&registry);
        sync_registry_packs(&mut src, &store_dir, &opts).map_err(|e| e.to_string())?
    };

    if json_output {
        print!("{{\"synced\":[");
        for (idx, o) in outcomes.iter().enumerate() {
            if idx > 0 {
                print!(",");
            }
            print!(
                "{{\"pack_id\":\"{}\",\"active_rev\":\"{}\",\"catalog_epoch\":{},\"live_docs\":{},\"compacted\":{},\"up_to_date\":{}}}",
                escape_json(&o.pack_id),
                escape_json(&o.active_rev),
                o.catalog_epoch,
                o.live_docs,
                o.compacted,
                o.was_already_up_to_date,
            );
        }
        println!("]}}");
    } else {
        for o in &outcomes {
            println!(
                "SYNC OK pack={} rev={} epoch={} live_docs={} compacted={} up_to_date={}",
                o.pack_id,
                o.active_rev,
                o.catalog_epoch,
                o.live_docs,
                o.compacted,
                o.was_already_up_to_date,
            );
        }
    }
    Ok(())
}

fn cmd_fetch(args: &[String]) -> Result<(), String> {
    let mut url: Option<String> = None;
    let mut anchor: Option<String> = None;
    let mut max_chars: usize = DEFAULT_MAX_CHARS;
    let mut respect_robots = true;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--anchor" => anchor = Some(next_val(args, &mut i, "--anchor")?.to_owned()),
            "--max-chars" => {
                max_chars = next_val(args, &mut i, "--max-chars")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --max-chars integer".to_owned())?;
            }
            "--ignore-robots" => respect_robots = false,
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'fetch'"));
            }
            u => {
                if url.is_some() {
                    return Err("only one <url> positional argument is allowed".to_owned());
                }
                url = Some(u.to_owned());
            }
        }
        i += 1;
    }

    let raw_url = url.ok_or_else(|| "missing <url> for 'seark fetch'".to_owned())?;
    if anchor.is_none()
        && let Some((_, frag)) = raw_url.split_once('#')
        && !frag.is_empty()
    {
        anchor = Some(frag.to_owned());
    }

    let mut fetcher = GroundingFetcher::default();
    let doc = fetcher
        .fetch_cli_url(
            &raw_url,
            &FetchOptions {
                anchor,
                max_chars,
                respect_robots_txt: respect_robots,
                ..FetchOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;

    if json_output {
        println!(
            "{{\"final_url\":\"{}\",\"status\":{},\"content_type\":\"{}\",\"title\":\"{}\",\"redirect_hops\":{},\"trust_level\":\"{}\",\"content\":\"{}\"}}",
            escape_json(&doc.final_url),
            doc.status,
            escape_json(&doc.content_type),
            escape_json(&doc.title),
            doc.redirect_hops,
            escape_json(doc.trust_level),
            escape_json(&doc.extracted_text),
        );
    } else {
        println!(
            "FETCH OK [{}] status={} hops={} title=\"{}\"",
            doc.trust_level, doc.status, doc.redirect_hops, doc.title
        );
        println!("URL: {}", doc.final_url);
        println!("{}", doc.extracted_text);
    }
    Ok(())
}

fn cmd_mcp(args: &[String]) -> Result<(), String> {
    let mut http_bind: Option<String> = None;
    let mut stdio_mode = true;
    let mut base_paths: Vec<PathBuf> = Vec::new();
    let mut delta_paths: Vec<PathBuf> = Vec::new();
    let mut tombstones_path: Option<PathBuf> = None;
    let mut store_dir: Option<PathBuf> = None;
    let mut use_workspace_hints = false;
    let mut use_workspace_code = false;
    let mut workspace_dir = PathBuf::from(".");
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut no_memory = false;
    let mut l2_mode = L2Mode::Off;
    let mut l2_providers_opt: Option<Vec<String>> = None;
    let mut l2_timeout_ms_opt: Option<u64> = None;
    let mut l2_json_url_opt: Option<String> = None;
    let mut offline_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--stdio" => {
                stdio_mode = true;
                http_bind = None;
            }
            "--http" => {
                stdio_mode = false;
                let bind = if args.get(i + 1).is_some_and(|next| !next.starts_with('-')) {
                    next_val(args, &mut i, "--http")?.to_owned()
                } else {
                    "127.0.0.1:29484".to_owned()
                };
                http_bind = Some(bind);
            }
            "--packs" | "--pack" => {
                for p in next_val(args, &mut i, "--packs")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                {
                    base_paths.push(PathBuf::from(p.trim()));
                }
            }
            "--delta" => delta_paths.push(PathBuf::from(next_val(args, &mut i, "--delta")?)),
            "--tombstones" => {
                tombstones_path = Some(PathBuf::from(next_val(args, &mut i, "--tombstones")?))
            }
            "--store" => store_dir = Some(PathBuf::from(next_val(args, &mut i, "--store")?)),
            "--workspace-hints" => use_workspace_hints = true,
            "--workspace-code" => use_workspace_code = true,
            "--workspace-dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?))
            }
            "--no-memory" => no_memory = true,
            "--l2" => {
                let raw = next_val(args, &mut i, "--l2")?;
                l2_mode = L2Mode::parse(raw).ok_or_else(|| {
                    format!("invalid --l2 mode '{raw}' (expected off, auto, or always)")
                })?;
            }
            "--l2-providers" => {
                let parsed = parse_provider_csv(next_val(args, &mut i, "--l2-providers")?);
                if !parsed.is_empty() {
                    l2_providers_opt = Some(parsed);
                }
            }
            "--l2-timeout-ms" => {
                l2_timeout_ms_opt = Some(
                    next_val(args, &mut i, "--l2-timeout-ms")?
                        .parse::<u64>()
                        .map_err(|_| "invalid --l2-timeout-ms integer".to_owned())?
                        .clamp(100, 30_000),
                );
            }
            "--l2-json-url" => {
                l2_json_url_opt = Some(next_val(args, &mut i, "--l2-json-url")?.to_owned());
            }
            "--offline" => offline_only = true,
            other => return Err(format!("unknown option '{other}' for 'mcp'")),
        }
        i += 1;
    }

    if (!delta_paths.is_empty() || tombstones_path.is_some()) && base_paths.len() > 1 {
        return Err("--delta / --tombstones apply to a single base pack in --packs".to_owned());
    }

    let workspace_hints = if use_workspace_hints {
        Some(
            resolve_workspace_hints(&workspace_dir)
                .map_err(|e| format!("failed to resolve workspace hints: {e}"))?,
        )
    } else {
        None
    };

    let effective_store = store_dir.clone().unwrap_or_else(default_store_dir);
    if use_workspace_code {
        let _ = sync_worktree_pack(
            &workspace_dir,
            &effective_store,
            &WorktreeSyncOptions::default(),
        )
        .map_err(|e| {
            format!(
                "failed to sync workspace code '{}': {e}",
                workspace_dir.display()
            )
        })?;
    }
    let mut raw_entries: Vec<(String, Option<String>, VerifiedPackBundle)> = Vec::new();
    for (idx, bp) in base_paths.iter().enumerate() {
        let deltas_slice: &[PathBuf] = if idx == 0 { &delta_paths } else { &[] };
        let tb_ref = if idx == 0 {
            tombstones_path.as_deref()
        } else {
            None
        };
        if bp.is_file() || bp.extension().and_then(|e| e.to_str()) == Some("srk") {
            let label = bp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack")
                .to_owned();
            let bundle = VerifiedPackBundle::open_fast_mount(bp, deltas_slice, tb_ref)
                .map_err(|e| e.to_string())?;
            raw_entries.push((label, None, bundle));
        } else if deltas_slice.is_empty()
            && tb_ref.is_none()
            && let Some(pack_id) = bp.to_str()
        {
            let m = open_store_pack_fast(&effective_store, pack_id)
                .map_err(|e| format!("pack '{pack_id}' not found in store: {e}"))?;
            raw_entries.push((m.pack_id, Some(m.active_rev.rev), m.bundle));
        } else {
            let label = bp
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack")
                .to_owned();
            let bundle = VerifiedPackBundle::open_fast_mount(bp, deltas_slice, tb_ref)
                .map_err(|e| e.to_string())?;
            raw_entries.push((label, None, bundle));
        }
    }

    if base_paths.is_empty() || store_dir.is_some() {
        let store_mounted = load_store_bundles(&effective_store, workspace_hints.as_ref())?;
        for m in store_mounted {
            raw_entries.push((m.pack_id, Some(m.active_rev.rev), m.bundle));
        }
    }

    let mut descriptors = Vec::with_capacity(raw_entries.len());
    for (label, active_rev, bundle) in &raw_entries {
        let mount = mount_bundle_view(bundle)?;
        descriptors.push(MountedPackDescriptor {
            label: label.clone(),
            active_rev: active_rev.clone(),
            report: bundle.report().clone(),
            mount,
        });
    }

    let (memory_path, initial_memory) = if no_memory {
        (None, None)
    } else {
        let mpath =
            resolve_default_memory_path(memory_path_opt.as_deref(), Some(workspace_dir.as_path()));
        let ws_label = workspace_dir.to_string_lossy();
        let mem = load_or_init_memory_store(&mpath, &ws_label)
            .map_err(|e| format!("failed to load L0 memory '{}': {e}", mpath.display()))?;
        (Some(mpath), Some(mem))
    };

    let mut l2_config = L2RuntimeConfig::from_env_and_optional_toml(None);
    if let Some(ms) = l2_timeout_ms_opt {
        l2_config.timeout_ms = ms;
    }
    if let Some(url) = l2_json_url_opt {
        l2_config.set_custom_json_endpoint(url, None);
    }
    if let Some(filter) = l2_providers_opt {
        l2_config.default_filter = Some(filter);
    }
    let effective_l2_mode = if offline_only { L2Mode::Off } else { l2_mode };
    let l2_executor: Option<Arc<dyn seark_io::l2_providers::L2JsonExecutor>> = if offline_only {
        None
    } else {
        Some(Arc::new(LiveL2JsonExecutor))
    };

    let config = McpServerConfig {
        now_epoch_days: current_epoch_days(),
        workspace_hints,
        memory_enabled: !no_memory,
        memory_path,
        store_dir: Some(effective_store),
        initial_memory,
        workspace_code_dir: use_workspace_code.then(|| workspace_dir.clone()),
        workspace_auto_sync: use_workspace_code,
        l2_mode: effective_l2_mode,
        l2_config,
        l2_offline_airgap: offline_only,
        l2_executor,
        ..McpServerConfig::default()
    };
    let kernels = simd_search_kernels();

    if offline_only {
        let mut engine = McpEngine::new(&descriptors, kernels, config, NoopOfflineFetcher);
        if stdio_mode {
            let stdin = io::stdin();
            let stdout = io::stdout();
            serve_stdio(stdin.lock(), stdout.lock(), &mut engine).map_err(|e| e.to_string())
        } else {
            let bind = http_bind.as_deref().unwrap_or("127.0.0.1:29484");
            serve_http(bind, &mut engine, None).map_err(|e| e.to_string())
        }
    } else {
        let mut engine = McpEngine::new(
            &descriptors,
            kernels,
            config,
            LiveGroundingFetcher::default(),
        );
        if stdio_mode {
            let stdin = io::stdin();
            let stdout = io::stdout();
            serve_stdio(stdin.lock(), stdout.lock(), &mut engine).map_err(|e| e.to_string())
        } else {
            let bind = http_bind.as_deref().unwrap_or("127.0.0.1:29484");
            serve_http(bind, &mut engine, None).map_err(|e| e.to_string())
        }
    }
}

fn cmd_workspace(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("sync");
    match sub {
        "sync" => cmd_workspace_sync(&args[1..]),
        "status" => cmd_workspace_status(&args[1..]),
        arg if arg.starts_with('-') => cmd_workspace_sync(args),
        _ => Err("usage: seark workspace <sync|status> [options]".to_owned()),
    }
}

fn cmd_l2(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("status");
    match sub {
        "status" | "providers" => cmd_l2_status(&args[1..]),
        "search" => cmd_l2_search(&args[1..]),
        arg if arg.starts_with('-') => cmd_l2_status(args),
        _ => Err("usage: seark l2 <status|search> [options]".to_owned()),
    }
}

fn cmd_l2_status(args: &[String]) -> Result<(), String> {
    let mut config_path: Option<PathBuf> = None;
    let mut filter_opt: Option<Vec<String>> = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                config_path = Some(PathBuf::from(next_val(args, &mut i, "--config")?));
            }
            "--providers" => {
                let parsed = parse_provider_csv(next_val(args, &mut i, "--providers")?);
                if !parsed.is_empty() {
                    filter_opt = Some(parsed);
                }
            }
            "--json" => json_output = true,
            other => return Err(format!("unknown option '{other}' for 'l2 status'")),
        }
        i += 1;
    }

    let cfg = L2RuntimeConfig::from_env_and_optional_toml(config_path.as_deref());
    let active = cfg.active_providers(filter_opt.as_deref());
    let default_cfg_path = config_path.or_else(default_l2_config_path);

    if json_output {
        let cfg_str = default_cfg_path
            .as_ref()
            .map_or_else(String::new, |p| p.display().to_string());
        print!(
            "{{\"config_path\":\"{}\",\"timeout_ms\":{},\"rrf_k\":{},\"auto_min_score_q16\":{},\"trust_cap_q16\":{},\"ready_count\":{},\"providers\":[",
            escape_json(&cfg_str),
            cfg.timeout_ms,
            cfg.rrf_k,
            cfg.auto_min_score_q16,
            cfg.trust_cap_q16,
            active.len(),
        );
        for (idx, p) in cfg.providers.iter().enumerate() {
            if idx > 0 {
                print!(",");
            }
            print!(
                "{{\"id\":\"{}\",\"ready\":{},\"requires_api_key\":{},\"has_credentials\":{},\"weight_q16\":{}}}",
                escape_json(&p.id),
                p.is_ready(),
                p.requires_api_key,
                p.api_key.as_deref().is_some_and(|k| !k.is_empty()),
                p.weight_q16,
            );
        }
        println!("]}}");
    } else {
        println!(
            "L2 JSON Meta-Aggregator (timeout={} ms, rrf_k={}, auto_min_q16={}, trust_cap_q16={}, ready={}/{})",
            cfg.timeout_ms,
            cfg.rrf_k,
            cfg.auto_min_score_q16,
            cfg.trust_cap_q16,
            active.len(),
            cfg.providers.len(),
        );
        for p in &cfg.providers {
            let state = if p.is_ready() {
                "READY"
            } else if p.requires_api_key {
                "MISSING_API_KEY"
            } else {
                "UNCONFIGURED_URL"
            };
            println!(
                "  - {:<13} [{:<16}] weight_q16={} (key_required={})",
                p.id, state, p.weight_q16, p.requires_api_key
            );
        }
    }
    Ok(())
}

fn cmd_l2_search(args: &[String]) -> Result<(), String> {
    let mut query: Option<String> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut filter_opt: Option<Vec<String>> = None;
    let mut timeout_ms_opt: Option<u64> = None;
    let mut time_range = L2TimeRange::Any;
    let mut custom_json_url: Option<String> = None;
    let mut top_k: usize = 5;
    let mut budget_tokens: Option<usize> = None;
    let mut save_memory = false;
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut compact_context = false;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                config_path = Some(PathBuf::from(next_val(args, &mut i, "--config")?));
            }
            "--providers" => {
                let parsed = parse_provider_csv(next_val(args, &mut i, "--providers")?);
                if !parsed.is_empty() {
                    filter_opt = Some(parsed);
                }
            }
            "--timeout-ms" => {
                timeout_ms_opt = Some(
                    next_val(args, &mut i, "--timeout-ms")?
                        .parse::<u64>()
                        .map_err(|_| "invalid --timeout-ms integer".to_owned())?
                        .clamp(100, 30_000),
                );
            }
            "--time-range" => {
                let raw = next_val(args, &mut i, "--time-range")?;
                time_range = L2TimeRange::parse(raw).ok_or_else(|| {
                    format!(
                        "invalid --time-range '{raw}' (expected any, day, week, month, or year)"
                    )
                })?;
            }
            "--custom-json-url" => {
                custom_json_url = Some(next_val(args, &mut i, "--custom-json-url")?.to_owned());
            }
            "--top-k" => {
                top_k = next_val(args, &mut i, "--top-k")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --top-k integer".to_owned())?
                    .clamp(1, 25);
            }
            "--budget-tokens" => {
                budget_tokens = Some(
                    next_val(args, &mut i, "--budget-tokens")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --budget-tokens integer".to_owned())?,
                );
            }
            "--save-memory" => save_memory = true,
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?));
            }
            "--compact-context" => compact_context = true,
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'l2 search'"));
            }
            q => {
                if let Some(existing) = &mut query {
                    existing.push(' ');
                    existing.push_str(q);
                } else {
                    query = Some(q.to_owned());
                }
            }
        }
        i += 1;
    }

    let query = query.ok_or_else(|| "missing <query> for 'seark l2 search'".to_owned())?;
    let mut cfg = L2RuntimeConfig::from_env_and_optional_toml(config_path.as_deref());
    if let Some(ms) = timeout_ms_opt {
        cfg.timeout_ms = ms;
    }
    if let Some(url) = custom_json_url {
        cfg.set_custom_json_endpoint(url, None);
    }

    let empty_local = SearchResponse {
        hits: Vec::new(),
        live_candidate_count: 0,
        has_identifiers: false,
        should_fallback_to_l2: true,
        timings: SearchTimings::default(),
    };
    let rep = execute_l2_meta_search(
        &LiveL2JsonExecutor,
        &cfg,
        L2Mode::Always,
        filter_opt.as_deref(),
        &query,
        top_k,
        time_range,
        current_epoch_days(),
        &empty_local,
    );

    let mut cached_to_l0 = 0usize;
    if save_memory && !rep.fused_hits.is_empty() {
        let mem_path =
            resolve_default_memory_path(memory_path_opt.as_deref(), Some(Path::new(".")));
        let mut store = load_or_init_memory_store(&mem_path, "cli-l2")
            .map_err(|e| format!("failed to load L0 memory '{}': {e}", mem_path.display()))?;
        cached_to_l0 =
            cache_l2_hits_into_l0_memory(&mut store, &rep.fused_hits, current_epoch_secs(), top_k);
        save_memory_store_atomic(&mem_path, &store)
            .map_err(|e| format!("failed to save L0 memory: {e}"))?;
    }

    let packed = pack_search_hits(
        &rep.response,
        &BudgetPackConfig {
            budget_tokens,
            passthrough: false,
            min_score_q16: None,
            dedup_session: false,
        },
        None,
    );

    if compact_context && !json_output {
        if !packed.packed_context.is_empty() {
            print!("{}", packed.packed_context);
        }
        return Ok(());
    }

    if json_output {
        print!(
            "{{\"query\":\"{}\",\"providers_queried\":{},\"providers_succeeded\":{},\"raw_hit_count\":{},\"elapsed_us\":{},\"packed_tokens\":{},\"cached_to_l0\":{},\"diagnostics\":[",
            escape_json(&query),
            rep.providers_queried,
            rep.providers_succeeded,
            rep.raw_hit_count,
            rep.total_elapsed_us,
            packed.packed_tokens,
            cached_to_l0,
        );
        for (idx, d) in rep.diagnostics.iter().enumerate() {
            if idx > 0 {
                print!(",");
            }
            print!(
                "{{\"provider_id\":\"{}\",\"elapsed_us\":{},\"hit_count\":{}",
                escape_json(&d.provider_id),
                d.elapsed_us,
                d.hit_count,
            );
            if let Some(ref err) = d.error {
                print!(",\"error\":\"{}\"", escape_json(err));
            }
            print!("}}");
        }
        print!(
            "],\"packed_context\":\"{}\",\"hits\":[",
            escape_json(&packed.packed_context)
        );
        for (idx, ph) in packed.hits.iter().enumerate() {
            if idx > 0 {
                print!(",");
            }
            let h = &ph.hit;
            let fh_opt = rep
                .fused_hits
                .iter()
                .find(|fh| fh.canonical_url == h.meta.url);
            let provs = fh_opt.map_or_else(String::new, |fh| {
                fh.providers
                    .iter()
                    .map(|p| format!("\"{}\"", escape_json(p)))
                    .collect::<Vec<_>>()
                    .join(",")
            });
            print!(
                "{{\"rank\":{},\"score_q16\":{},\"raw_rrf_q16\":{},\"providers\":[{}],\"url\":\"{}\",\"title\":\"{}\"",
                idx + 1,
                h.score_q16.raw(),
                h.sparse_q16.raw(),
                provs,
                escape_json(&h.meta.url),
                escape_json(&h.meta.title),
            );
            if let Some(ref body) = ph.trimmed_body {
                print!(",\"body\":\"{}\"", escape_json(body));
            }
            print!("}}");
        }
        println!("]}}");
    } else {
        println!(
            "L2 META-SEARCH: \"{}\" (providers={}/{}, raw_hits={}, packed_tokens={}, elapsed={:.2} ms)",
            query,
            rep.providers_succeeded,
            rep.providers_queried,
            rep.raw_hit_count,
            packed.packed_tokens,
            (rep.total_elapsed_us as f64) / 1000.0,
        );
        for d in &rep.diagnostics {
            match &d.error {
                Some(err) => println!(
                    "  provider {:<13}: ERROR ({:.2} ms) — {}",
                    d.provider_id,
                    (d.elapsed_us as f64) / 1000.0,
                    err
                ),
                None => println!(
                    "  provider {:<13}: {} hits ({:.2} ms)",
                    d.provider_id,
                    d.hit_count,
                    (d.elapsed_us as f64) / 1000.0
                ),
            }
        }
        for (idx, ph) in packed.hits.iter().enumerate() {
            let h = &ph.hit;
            println!(
                "  [{}] [L2-WEB] score={:.4} (q16={} | rrf={}) {} [{}]",
                idx + 1,
                (h.score_q16.raw() as f64) / 65_536.0,
                h.score_q16.raw(),
                h.sparse_q16.raw(),
                h.meta.title,
                h.meta.breadcrumb,
            );
            println!("      {}", h.meta.url);
            if let Some(ref body) = ph.trimmed_body {
                let preview: String = body.chars().take(150).collect();
                println!("      snippet: {preview}");
            }
        }
    }
    Ok(())
}

fn cmd_workspace_sync(args: &[String]) -> Result<(), String> {
    let mut workspace_dir = PathBuf::from(".");
    let mut store_dir: Option<PathBuf> = None;
    let mut pack_id_override: Option<String> = None;
    let mut scope_tag_override: Option<String> = None;
    let mut dense_dim: u16 = WORKTREE_DEFAULT_DENSE_DIM;
    let mut force_rebuild = false;
    let mut force_compact = false;
    let mut force_hash_check = false;
    let mut auto_compact = true;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--workspace-dir" | "--dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--store" => store_dir = Some(PathBuf::from(next_val(args, &mut i, "--store")?)),
            "--pack-id" => pack_id_override = Some(next_val(args, &mut i, "--pack-id")?.to_owned()),
            "--scope-tag" | "--scope" => {
                scope_tag_override = Some(next_val(args, &mut i, "--scope-tag")?.to_owned())
            }
            "--dense-dim" => {
                dense_dim = next_val(args, &mut i, "--dense-dim")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --dense-dim integer".to_owned())?;
            }
            "--force-rebuild" | "--rebuild" => force_rebuild = true,
            "--force-compact" | "--compact" => force_compact = true,
            "--force-hash" => force_hash_check = true,
            "--no-auto-compact" => auto_compact = false,
            "--json" => json_output = true,
            other => return Err(format!("unknown option '{other}' for 'workspace sync'")),
        }
        i += 1;
    }

    if !(64..=4096).contains(&dense_dim) || !dense_dim.is_multiple_of(64) {
        return Err("--dense-dim must be a multiple of 64 in 64..=4096".to_owned());
    }

    let eff_store = store_dir.unwrap_or_else(default_store_dir);
    let rep = sync_worktree_pack(
        &workspace_dir,
        &eff_store,
        &WorktreeSyncOptions {
            pack_id_override,
            scope_tag_override,
            dense_dim,
            force_hash_check,
            force_rebuild,
            force_compact,
            auto_compact,
            ..WorktreeSyncOptions::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let elapsed_ms = (rep.elapsed_micros as f64) / 1000.0;
    if json_output {
        println!(
            "{{\"pack_id\":\"{}\",\"scope_tag\":\"{}\",\"workspace_dir\":\"{}\",\"active_rev\":\"{}\",\"sync_seq\":{},\"generation_id\":{},\"delta_count\":{},\"indexed_files\":{},\"fast_unchanged_files\":{},\"hash_unchanged_files\":{},\"updated_or_added_files\":{},\"deleted_files\":{},\"live_docs\":{},\"deleted_docs\":{},\"compacted\":{},\"was_noop\":{},\"elapsed_us\":{},\"elapsed_ms\":{elapsed_ms:.3}}}",
            escape_json(&rep.pack_id),
            escape_json(&rep.scope_tag),
            escape_json(&rep.workspace_dir.to_string_lossy()),
            escape_json(&rep.active_rev),
            rep.sync_seq,
            rep.generation_id,
            rep.delta_count,
            rep.indexed_files,
            rep.fast_unchanged_files,
            rep.hash_unchanged_files,
            rep.updated_or_added_files,
            rep.deleted_files,
            rep.live_docs,
            rep.deleted_docs,
            rep.compacted,
            rep.was_noop,
            rep.elapsed_micros,
        );
    } else {
        println!(
            "WORKSPACE SYNC OK pack={} rev={} gen={} deltas={} files={} (unchanged={} changed={} deleted={}) live_docs={} deleted_docs={} compacted={} noop={} elapsed={elapsed_ms:.3} ms",
            rep.pack_id,
            rep.active_rev,
            rep.generation_id,
            rep.delta_count,
            rep.indexed_files,
            rep.fast_unchanged_files + rep.hash_unchanged_files,
            rep.updated_or_added_files,
            rep.deleted_files,
            rep.live_docs,
            rep.deleted_docs,
            rep.compacted,
            rep.was_noop,
        );
    }
    Ok(())
}

fn cmd_workspace_status(args: &[String]) -> Result<(), String> {
    let mut workspace_dir = PathBuf::from(".");
    let mut store_dir: Option<PathBuf> = None;
    let mut pack_id_override: Option<String> = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--workspace-dir" | "--dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--store" => store_dir = Some(PathBuf::from(next_val(args, &mut i, "--store")?)),
            "--pack-id" => pack_id_override = Some(next_val(args, &mut i, "--pack-id")?.to_owned()),
            "--json" => json_output = true,
            other => return Err(format!("unknown option '{other}' for 'workspace status'")),
        }
        i += 1;
    }

    let eff_store = store_dir.unwrap_or_else(default_store_dir);
    let status_opt =
        inspect_worktree_pack_status(&workspace_dir, &eff_store, pack_id_override.as_deref())
            .map_err(|e| e.to_string())?;

    match status_opt {
        Some(st) => {
            if json_output {
                println!(
                    "{{\"indexed\":true,\"pack_id\":\"{}\",\"workspace_dir\":\"{}\",\"active_rev\":\"{}\",\"sync_seq\":{},\"tracked_files\":{},\"base_docs\":{},\"delta_count\":{},\"delta_docs\":{},\"deleted_docs\":{},\"live_docs\":{},\"compaction_needed\":{}}}",
                    escape_json(&st.pack_id),
                    escape_json(&st.workspace_dir.to_string_lossy()),
                    escape_json(&st.active_rev),
                    st.sync_seq,
                    st.tracked_files,
                    st.base_docs,
                    st.delta_count,
                    st.delta_docs,
                    st.deleted_docs,
                    st.live_docs,
                    st.compaction_needed,
                );
            } else {
                println!(
                    "WORKSPACE STATUS pack={} rev={} seq={} files={} base_docs={} deltas={} ({} docs) deleted={} live_docs={} compaction_needed={}",
                    st.pack_id,
                    st.active_rev,
                    st.sync_seq,
                    st.tracked_files,
                    st.base_docs,
                    st.delta_count,
                    st.delta_docs,
                    st.deleted_docs,
                    st.live_docs,
                    st.compaction_needed,
                );
            }
        }
        None => {
            if json_output {
                println!(
                    "{{\"indexed\":false,\"workspace_dir\":\"{}\"}}",
                    escape_json(&workspace_dir.to_string_lossy())
                );
            } else {
                println!(
                    "WORKSPACE STATUS not_indexed (dir={}; run 'seark workspace sync')",
                    workspace_dir.display()
                );
            }
        }
    }
    Ok(())
}

fn cmd_memory(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("");
    match sub {
        "save" => cmd_memory_save(&args[1..]),
        "list" | "status" => cmd_memory_list(&args[1..]),
        "delete" | "rm" => cmd_memory_delete(&args[1..]),
        "gc" => cmd_memory_gc(&args[1..]),
        "promote" => cmd_memory_promote(&args[1..]),
        _ => Err("usage: seark memory <save|list|delete|gc|promote> [options]".to_owned()),
    }
}

fn cmd_memory_save(args: &[String]) -> Result<(), String> {
    let mut title: Option<String> = None;
    let mut body: Option<String> = None;
    let mut key = String::new();
    let mut anchor = String::new();
    let mut scope_tag = String::new();
    let mut doc_type = String::from("finding");
    let mut ttl_secs: Option<u32> = None;
    let mut pinned = false;
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut workspace_dir = PathBuf::from(".");
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--title" => title = Some(next_val(args, &mut i, "--title")?.to_owned()),
            "--body" => body = Some(next_val(args, &mut i, "--body")?.to_owned()),
            "--key" | "--url" | "--symbol" => key = next_val(args, &mut i, "--key")?.to_owned(),
            "--anchor" => anchor = next_val(args, &mut i, "--anchor")?.to_owned(),
            "--scope" => scope_tag = next_val(args, &mut i, "--scope")?.to_owned(),
            "--doc-type" => doc_type = next_val(args, &mut i, "--doc-type")?.to_owned(),
            "--ttl-secs" => {
                let v = next_val(args, &mut i, "--ttl-secs")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --ttl-secs integer".to_owned())?;
                ttl_secs = Some(v.clamp(1, u64::from(u32::MAX)) as u32);
            }
            "--ttl-hours" => {
                let h = next_val(args, &mut i, "--ttl-hours")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --ttl-hours integer".to_owned())?;
                ttl_secs = Some(h.saturating_mul(3600).clamp(1, u64::from(u32::MAX)) as u32);
            }
            "--pin" | "--pinned" => pinned = true,
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?))
            }
            "--workspace-dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--json" => json_output = true,
            other => return Err(format!("unknown option '{other}' for 'memory save'")),
        }
        i += 1;
    }

    let title = title.ok_or_else(|| "missing --title for 'seark memory save'".to_owned())?;
    let body = body.ok_or_else(|| "missing --body for 'seark memory save'".to_owned())?;
    let mpath =
        resolve_default_memory_path(memory_path_opt.as_deref(), Some(workspace_dir.as_path()));
    let mut store = load_or_init_memory_store(&mpath, &workspace_dir.to_string_lossy())
        .map_err(|e| e.to_string())?;
    let out = store.upsert(
        MemoryEntryInput {
            key,
            anchor,
            title,
            body,
            scope_tag,
            doc_type,
            ttl_secs,
            pinned,
        },
        current_epoch_secs(),
    );
    save_memory_store_atomic(&mpath, &store).map_err(|e| e.to_string())?;

    if json_output {
        println!(
            "{{\"slot_id\":{},\"mem_key_hash\":\"{:016x}\",\"url\":\"{}\",\"anchor\":\"{}\",\"was_updated\":{},\"hit_count\":{},\"pinned\":{},\"logical_clock\":{},\"memory_path\":\"{}\"}}",
            out.slot_id,
            out.mem_key_hash,
            escape_json(&out.url),
            escape_json(&out.anchor),
            out.was_updated,
            out.hit_count,
            out.pinned,
            out.logical_clock,
            escape_json(&mpath.to_string_lossy()),
        );
    } else {
        println!(
            "MEMORY SAVE OK slot={} key={:016x} hits={} pinned={} updated={} url={} (file={})",
            out.slot_id,
            out.mem_key_hash,
            out.hit_count,
            out.pinned,
            out.was_updated,
            out.url,
            mpath.display()
        );
    }
    Ok(())
}

fn cmd_memory_list(args: &[String]) -> Result<(), String> {
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut workspace_dir = PathBuf::from(".");
    let mut include_expired = false;
    let mut limit: usize = 50;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?))
            }
            "--workspace-dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--include-expired" => include_expired = true,
            "--limit" => {
                limit = next_val(args, &mut i, "--limit")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --limit integer".to_owned())?
                    .max(1);
            }
            "--json" => json_output = true,
            other => return Err(format!("unknown option '{other}' for 'memory list'")),
        }
        i += 1;
    }

    let mpath =
        resolve_default_memory_path(memory_path_opt.as_deref(), Some(workspace_dir.as_path()));
    let store = load_or_init_memory_store(&mpath, &workspace_dir.to_string_lossy())
        .map_err(|e| e.to_string())?;
    let now_secs = current_epoch_secs();
    let st = store.stats(now_secs);

    if json_output {
        print!(
            "{{\"memory_path\":\"{}\",\"logical_clock\":{},\"live_entries\":{},\"pinned_entries\":{},\"expired_entries\":{},\"deleted_entries\":{},\"promotable_entries\":{},\"entries\":[",
            escape_json(&mpath.to_string_lossy()),
            st.logical_clock,
            st.live_entries,
            st.pinned_entries,
            st.expired_entries,
            st.deleted_entries,
            st.promotable_entries,
        );
        let mut emitted = 0usize;
        for (idx, rec) in store.entries().iter().enumerate() {
            if rec.deleted {
                continue;
            }
            let live = rec.admit(idx as u32, now_secs);
            if live.is_none() && !include_expired {
                continue;
            }
            if emitted > 0 {
                print!(",");
            }
            let decay_raw = live.map_or(0, |w| w.decay_q16().raw());
            print!(
                "{{\"slot_id\":{},\"mem_key_hash\":\"{:016x}\",\"title\":\"{}\",\"url\":\"{}\",\"scope_tag\":\"{}\",\"pinned\":{},\"hit_count\":{},\"decay_q16\":{}}}",
                idx,
                rec.mem_key_hash,
                escape_json(&rec.title),
                escape_json(&rec.url),
                escape_json(&rec.scope_tag),
                rec.pinned,
                rec.hit_count,
                decay_raw,
            );
            emitted += 1;
            if emitted >= limit {
                break;
            }
        }
        println!("]}}");
    } else {
        println!(
            "L0 MEMORY {} (clock={}, live={}, pinned={}, promotable={}, expired={}, deleted={})",
            mpath.display(),
            st.logical_clock,
            st.live_entries,
            st.pinned_entries,
            st.promotable_entries,
            st.expired_entries,
            st.deleted_entries,
        );
        let mut shown = 0usize;
        for (idx, rec) in store.entries().iter().enumerate() {
            if rec.deleted {
                continue;
            }
            let live = rec.admit(idx as u32, now_secs);
            if live.is_none() && !include_expired {
                continue;
            }
            let decay_pct = live.map_or(0.0, |w| (w.decay_q16().raw() as f64) * 100.0 / 65_536.0);
            println!(
                "  - [slot={idx} key={:016x}] hits={} pinned={} ttl_health={:.1}% {} ({})",
                rec.mem_key_hash, rec.hit_count, rec.pinned, decay_pct, rec.title, rec.url
            );
            shown += 1;
            if shown >= limit {
                break;
            }
        }
    }
    Ok(())
}

fn cmd_memory_delete(args: &[String]) -> Result<(), String> {
    let mut key: Option<String> = None;
    let mut anchor = String::new();
    let mut hash_hex: Option<String> = None;
    let mut run_gc = false;
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut workspace_dir = PathBuf::from(".");
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--key" | "--url" => key = Some(next_val(args, &mut i, "--key")?.to_owned()),
            "--anchor" => anchor = next_val(args, &mut i, "--anchor")?.to_owned(),
            "--hash" => hash_hex = Some(next_val(args, &mut i, "--hash")?.to_owned()),
            "--gc" => run_gc = true,
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?))
            }
            "--workspace-dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--json" => json_output = true,
            arg if arg.starts_with('-') => {
                return Err(format!("unknown option '{arg}' for 'memory delete'"));
            }
            positional => {
                if positional.len() == 16 && positional.bytes().all(|b| b.is_ascii_hexdigit()) {
                    hash_hex = Some(positional.to_owned());
                } else {
                    key = Some(positional.to_owned());
                }
            }
        }
        i += 1;
    }

    if key.is_none() && hash_hex.is_none() && !run_gc {
        return Err("provide <key_or_hash>, --key, --hash, or --gc".to_owned());
    }

    let mpath =
        resolve_default_memory_path(memory_path_opt.as_deref(), Some(workspace_dir.as_path()));
    let mut store = load_or_init_memory_store(&mpath, &workspace_dir.to_string_lossy())
        .map_err(|e| e.to_string())?;
    let mut deleted = false;
    if let Some(ref hx) = hash_hex {
        let h = u64::from_str_radix(hx.trim_start_matches("0x"), 16)
            .map_err(|_| format!("invalid 16-hex hash '{hx}'"))?;
        deleted |= store.delete_by_hash(h);
    }
    if let Some(ref k) = key {
        deleted |= store.delete_by_key(k, &anchor);
    }
    let now_secs = current_epoch_secs();
    let purged = if run_gc {
        store.gc_compact(now_secs)
    } else {
        0
    };
    if deleted || purged > 0 {
        save_memory_store_atomic(&mpath, &store).map_err(|e| e.to_string())?;
    }
    let st = store.stats(now_secs);

    if json_output {
        println!(
            "{{\"deleted\":{},\"purged_slots\":{},\"live_entries\":{},\"logical_clock\":{}}}",
            deleted, purged, st.live_entries, st.logical_clock
        );
    } else {
        println!(
            "MEMORY DELETE deleted={} purged_slots={} live_entries={}",
            deleted, purged, st.live_entries
        );
    }
    Ok(())
}

fn cmd_memory_gc(args: &[String]) -> Result<(), String> {
    let mut forwarded = vec!["--gc".to_owned()];
    forwarded.extend_from_slice(args);
    cmd_memory_delete(&forwarded)
}

fn cmd_memory_promote(args: &[String]) -> Result<(), String> {
    let mut to_pack: Option<String> = None;
    let mut out_srk: Option<PathBuf> = None;
    let mut pack_id_for_out = String::from("seark-memory");
    let mut store_dir: Option<PathBuf> = None;
    let mut memory_path_opt: Option<PathBuf> = None;
    let mut workspace_dir = PathBuf::from(".");
    let mut min_hits = DEFAULT_PROMOTE_MIN_HITS;
    let mut include_unpinned = true;
    let mut prune_promoted = false;
    let mut auto_compact = false;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--to-pack" => to_pack = Some(next_val(args, &mut i, "--to-pack")?.to_owned()),
            "--out" => out_srk = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--pack-id" => pack_id_for_out = next_val(args, &mut i, "--pack-id")?.to_owned(),
            "--store" => store_dir = Some(PathBuf::from(next_val(args, &mut i, "--store")?)),
            "--memory" => {
                memory_path_opt = Some(PathBuf::from(next_val(args, &mut i, "--memory")?))
            }
            "--workspace-dir" => {
                workspace_dir = PathBuf::from(next_val(args, &mut i, "--workspace-dir")?)
            }
            "--min-hits" => {
                min_hits = next_val(args, &mut i, "--min-hits")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --min-hits integer".to_owned())?
                    .max(1);
            }
            "--pinned-only" => include_unpinned = false,
            "--prune-promoted" => prune_promoted = true,
            "--auto-compact" => auto_compact = true,
            "--json" => json_output = true,
            other => return Err(format!("unknown option '{other}' for 'memory promote'")),
        }
        i += 1;
    }

    if to_pack.is_none() && out_srk.is_none() {
        return Err(
            "specify either '--to-pack <pack_id>' (store delta/base) or '--out <file.srk>'"
                .to_owned(),
        );
    }

    let mpath =
        resolve_default_memory_path(memory_path_opt.as_deref(), Some(workspace_dir.as_path()));
    let mut mem = load_or_init_memory_store(&mpath, &workspace_dir.to_string_lossy())
        .map_err(|e| e.to_string())?;
    let cfg = DiskPromoteConfig {
        min_hits,
        include_unpinned,
        prune_promoted,
        auto_compact,
    };
    let now_secs = current_epoch_secs();

    let rep = if let Some(ref out_file) = out_srk {
        let pid = to_pack.as_deref().unwrap_or(&pack_id_for_out);
        promote_l0_to_standalone_srk(&mut mem, out_file, pid, &cfg, now_secs)
            .map_err(|e| e.to_string())?
    } else {
        let eff_store = store_dir.unwrap_or_else(default_store_dir);
        let pid = to_pack.as_deref().unwrap_or("seark-memory");
        promote_l0_to_store_pack(&mut mem, &eff_store, pid, &cfg, now_secs)
            .map_err(|e| e.to_string())?
    };

    if rep.pruned_from_l0 > 0 {
        save_memory_store_atomic(&mpath, &mem).map_err(|e| e.to_string())?;
    }

    if json_output {
        println!(
            "{{\"pack_id\":\"{}\",\"output_path\":\"{}\",\"active_rev\":{},\"generation_id\":{},\"promoted_docs\":{},\"total_live_docs\":{},\"pruned_from_l0\":{},\"compacted\":{}}}",
            escape_json(&rep.pack_id),
            escape_json(&rep.output_path.to_string_lossy()),
            rep.active_rev
                .as_ref()
                .map_or_else(|| "null".to_owned(), |r| format!("\"{}\"", escape_json(r))),
            rep.generation_id,
            rep.promoted_docs,
            rep.total_live_docs,
            rep.pruned_from_l0,
            rep.compacted,
        );
    } else {
        println!(
            "MEMORY PROMOTE OK pack={} gen={} promoted={} total_live={} pruned={} compacted={} out={}",
            rep.pack_id,
            rep.generation_id,
            rep.promoted_docs,
            rep.total_live_docs,
            rep.pruned_from_l0,
            rep.compacted,
            rep.output_path.display()
        );
    }
    Ok(())
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn next_val<'a>(args: &'a [String], index: &mut usize, flag: &str) -> Result<&'a str, String> {
    *index += 1;
    args.get(*index)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn write_file_with_parents(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
    }
    fs::write(path, bytes).map_err(|e| format!("write '{}' failed: {e}", path.display()))
}

fn split_url_and_anchor(raw_key: &str) -> (String, String) {
    if let Some((base, frag)) = raw_key.split_once('#') {
        (base.to_owned(), frag.to_owned())
    } else {
        (raw_key.to_owned(), String::new())
    }
}

fn load_chunks(
    input_dir: &Path,
    default_scope_tag: &str,
    default_epoch_days: u16,
) -> Result<Vec<ChunkRecord>, String> {
    let tsv_path = input_dir.join("chunks.tsv");
    if tsv_path.is_file() {
        let raw = fs::read_to_string(&tsv_path)
            .map_err(|e| format!("failed to read '{}': {e}", tsv_path.display()))?;
        let mut out = Vec::new();
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 2 {
                return Err(format!("malformed line in chunks.tsv: '{line}'"));
            }
            let (url, anchor) = split_url_and_anchor(cols[0]);
            let body_text = cols[1].to_owned();
            let title = body_text
                .split_whitespace()
                .next()
                .unwrap_or(cols[0])
                .to_owned();
            let updated_epoch_days = cols
                .get(2)
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(default_epoch_days);
            let scope_tag = cols
                .get(3)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map_or_else(|| default_scope_tag.to_owned(), ToOwned::to_owned);
            out.push(ChunkRecord {
                url,
                anchor,
                title,
                breadcrumb: String::new(),
                doc_type: "chunk".to_owned(),
                scope_tag,
                updated_epoch_days,
                body_text,
            });
        }
        return Ok(out);
    }

    let mut entries: Vec<PathBuf> = fs::read_dir(input_dir)
        .map_err(|e| format!("failed to read dir '{}': {e}", input_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && matches!(p.extension().and_then(|s| s.to_str()), Some("txt" | "md"))
                && p.file_name().and_then(|s| s.to_str()) != Some("tombstones.txt")
        })
        .collect();
    entries.sort();

    let mut out = Vec::with_capacity(entries.len());
    for path in entries {
        let doc_key = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .to_owned();
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        let title = text
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or(&doc_key)
            .trim_start_matches('#')
            .trim()
            .to_owned();
        out.push(ChunkRecord {
            url: format!("https://local.seark.invalid/{doc_key}"),
            anchor: String::new(),
            title,
            breadcrumb: String::new(),
            doc_type: "doc".to_owned(),
            scope_tag: default_scope_tag.to_owned(),
            updated_epoch_days: default_epoch_days,
            body_text: text,
        });
    }
    Ok(out)
}

fn load_tombstones_txt(path: &Path) -> Result<BTreeMap<u16, BTreeSet<u32>>, String> {
    let mut map: BTreeMap<u16, BTreeSet<u32>> = BTreeMap::new();
    if !path.is_file() {
        return Ok(map);
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((g_str, id_str)) = trimmed.split_once(':') {
            let gen_id = g_str
                .parse::<u16>()
                .map_err(|_| format!("invalid gen_id in tombstones.txt: '{trimmed}'"))?;
            let doc_id = id_str
                .parse::<u32>()
                .map_err(|_| format!("invalid doc_id in tombstones.txt: '{trimmed}'"))?;
            map.entry(gen_id).or_default().insert(doc_id);
        } else {
            let doc_id = trimmed
                .parse::<u32>()
                .map_err(|_| format!("invalid doc_id in tombstones.txt: '{trimmed}'"))?;
            map.entry(0).or_default().insert(doc_id);
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("seark_cli_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn cli_pack_build_search_and_verify_bundle() {
        let dir = temp_dir("e2e_m1");
        let base_in = dir.join("base_in");
        let delta_in = dir.join("delta_in");
        fs::create_dir_all(&base_in).expect("base_in");
        fs::create_dir_all(&delta_in).expect("delta_in");

        fs::write(
            base_in.join("chunks.tsv"),
            "https://doc.rust-lang.org/std/vec/struct.Vec.html#method.push\tstd::vec::Vec::push Appends an element to the back of a collection E0597 --locked\t20001\trust-std\nhttps://doc.rust-lang.org/std/net/struct.Ipv4Addr.html\tstd::net::Ipv4Addr IPv4 socket address EINVAL\t20002\trust-std\n",
        )
        .expect("write base tsv");
        fs::write(base_in.join("tombstones.txt"), "0\n").expect("write tombstones.txt");
        fs::write(
            delta_in.join("d1.md"),
            "delta patch std::io::Error --frozen",
        )
        .expect("write delta md");

        let base_embed = dir.join("base_embed.srk");
        cmd_pack_build(&[
            "--input".into(),
            base_in.to_string_lossy().into(),
            "--out".into(),
            base_embed.to_string_lossy().into(),
            "--mode".into(),
            "embed_url_only".into(),
            "--quant".into(),
            "rabitq".into(),
            "--fine-sq4".into(),
            "--pack-id".into(),
            "rust-std".into(),
            "--dense-dim".into(),
            "512".into(),
        ])
        .expect("build base embed");
        let embed_bytes = fs::read(&base_embed).expect("read embed");
        let embed_view = SrkView::parse(&embed_bytes).expect("parse embed");
        assert!(!embed_view.header().flags.has_body_chunks());
        assert!(embed_view.header().flags.has_fine_dense());
        assert_eq!(embed_view.header().dense_quant, DenseQuant::RaBitQ);

        let base_full = dir.join("base_full.srk");
        let delta_full = dir.join("delta-0001.srk");
        let tb_bin = dir.join("tombstones.bin");
        cmd_pack_build(&[
            "--input".into(),
            base_in.to_string_lossy().into(),
            "--out".into(),
            base_full.to_string_lossy().into(),
            "--mode".into(),
            "full_text".into(),
            "--fine-sq4".into(),
            "--pack-id".into(),
            "rust-std".into(),
        ])
        .expect("build base full");
        cmd_pack_build(&[
            "--input".into(),
            delta_in.to_string_lossy().into(),
            "--out".into(),
            delta_full.to_string_lossy().into(),
            "--mode".into(),
            "full_text".into(),
            "--fine-sq4".into(),
            "--gen-id".into(),
            "1".into(),
            "--pack-id".into(),
            "rust-std".into(),
        ])
        .expect("build delta");
        cmd_pack_tombstones(&[
            "--pack-id".into(),
            "rust-std".into(),
            "--seq".into(),
            "2".into(),
            "--spec".into(),
            "0:2:0;1:1:".into(),
            "--out".into(),
            tb_bin.to_string_lossy().into(),
        ])
        .expect("build tombstones");

        cmd_verify(&[
            base_full.to_string_lossy().into(),
            "--delta".into(),
            delta_full.to_string_lossy().into(),
            "--tombstones".into(),
            tb_bin.to_string_lossy().into(),
            "--json".into(),
        ])
        .expect("verify bundle");

        cmd_search(&[
            "std::net::Ipv4Addr".into(),
            "--packs".into(),
            base_full.to_string_lossy().into(),
            "--delta".into(),
            delta_full.to_string_lossy().into(),
            "--tombstones".into(),
            tb_bin.to_string_lossy().into(),
            "--json".into(),
        ])
        .expect("search bundle");

        let compacted_out = dir.join("compacted.srk");
        cmd_pack_compact(&[
            base_full.to_string_lossy().into(),
            "--delta".into(),
            delta_full.to_string_lossy().into(),
            "--tombstones".into(),
            tb_bin.to_string_lossy().into(),
            "--out".into(),
            compacted_out.to_string_lossy().into(),
            "--if-needed".into(),
            "--json".into(),
        ])
        .expect("compact bundle");
        assert!(compacted_out.is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_workspace_sync_status_and_search_workspace_code() {
        let dir = temp_dir("ws_cli");
        let ws = dir.join("proj");
        let store = dir.join("store");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("src/lib.rs"),
            "pub fn verify_katakana_worktree_cli(x: u32) -> u32 { x + 1 }\n",
        )
        .unwrap();

        cmd_workspace(&[
            "sync".into(),
            "--workspace-dir".into(),
            ws.to_string_lossy().into(),
            "--store".into(),
            store.to_string_lossy().into(),
            "--json".into(),
        ])
        .expect("workspace sync");

        cmd_workspace(&[
            "status".into(),
            "--workspace-dir".into(),
            ws.to_string_lossy().into(),
            "--store".into(),
            store.to_string_lossy().into(),
            "--json".into(),
        ])
        .expect("workspace status");

        cmd_search(&[
            "ベリファイカタカナワークツリー".into(),
            "--workspace-code".into(),
            "--workspace-dir".into(),
            ws.to_string_lossy().into(),
            "--store".into(),
            store.to_string_lossy().into(),
            "--no-memory".into(),
            "--json".into(),
        ])
        .expect("search --workspace-code");

        seark_io::registry::clear_readonly_tree(&dir);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_l2_status_json_lists_ready_zero_key_providers() {
        cmd_l2(&["status".into(), "--json".into()]).expect("seark l2 status --json");
    }
}
