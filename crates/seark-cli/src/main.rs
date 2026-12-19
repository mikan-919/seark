// SPDX-License-Identifier: MIT OR Apache-2.0
//! `seark` CLI — deterministic `.srk` v1 pack builder, tombstone builder, and zero-copy verifier.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use seark_core::hash::xxh3_64;
use seark_core::ident_index::{
    IdentEntry, IdentIndex, expand_symbol_index_terms, extract_query_identifiers,
};
use seark_core::srk_format::{DenseQuant, SectionKind, SrkFlags};
use seark_core::srk_writer::{SrkBuilder, SrkPackMeta, SrkSectionInput, encode_tombstone_bitset};
use seark_core::tombstone::TombstoneFileBuilder;
use seark_io::{VerifiedPackBundle, verify_single_srk};

const DEFAULT_MODEL_ID: &str = "seark-m0-binary1b-v1";
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackMode {
    EmbedUrlOnly,
    FullText,
}

#[derive(Debug, Clone)]
struct ChunkRecord {
    doc_key: String,
    text: String,
    updated_epoch_days: u16,
    scope_tag_id: u16,
}

fn verify_simd_kernel_sanity() -> Result<(), String> {
    let probe = [-128i8, 127, -64, 64];
    let got = seark_simd::dot_i8(&probe, &probe);
    if got != 40_705 {
        return Err(format!("SIMD self-check failed: expected 40705, got {got}"));
    }
    Ok(())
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
                "tombstones" => cmd_pack_tombstones(&args[2..]),
                _ => Err("usage: seark pack <build|tombstones> [options]".to_owned()),
            }
        }
        "verify" => cmd_verify(&args[1..]),
        other => Err(format!("unknown command '{other}'; run 'seark --help'")),
    }
}

fn print_help() {
    println!(
        "\
seark {VERSION} — Clean-room local-first sparse-dense hybrid search & MCP grounding engine

USAGE:
    seark pack build --input <dir> --out <file.srk> [--mode embed_url_only|full_text] [--gen-id 0] [--pack-id <name>] [--dense-dim 512] [--tombstones-out <tombstones.bin>]
    seark pack build --tombstones-only --pack-id <name> --seq <u64> --spec <gen:num_docs:id1,id2;...> --out <tombstones.bin>
    seark pack tombstones --pack-id <name> --seq <u64> --spec <gen:num_docs:id1,id2;...> --out <tombstones.bin>
    seark verify <base.srk> [--delta <delta.srk>...] [--tombstones <tombstones.bin>] [--json]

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
    let mut out_path: Option<PathBuf> = None;
    let mut mode = PackMode::EmbedUrlOnly;
    let mut gen_id: u16 = 0;
    let mut pack_id_name = String::from("default-pack");
    let mut dense_dim: u16 = 512;
    let mut tombstones_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input_dir = Some(PathBuf::from(next_val(args, &mut i, "--input")?)),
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
            "--gen-id" => {
                gen_id = next_val(args, &mut i, "--gen-id")?
                    .parse::<u16>()
                    .map_err(|_| "invalid --gen-id integer".to_owned())?;
            }
            "--pack-id" => pack_id_name = next_val(args, &mut i, "--pack-id")?.to_owned(),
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

    let input_dir = input_dir.ok_or_else(|| "missing required --input <dir>".to_owned())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <file.srk>".to_owned())?;
    if !(64..=4096).contains(&dense_dim) || !dense_dim.is_multiple_of(64) {
        return Err("--dense-dim must be a multiple of 64 in 64..=4096".to_owned());
    }

    let chunks = load_chunks(&input_dir)?;
    if chunks.is_empty() {
        return Err(format!(
            "no chunks found in '{}' (provide chunks.tsv or *.md / *.txt files)",
            input_dir.display()
        ));
    }
    let num_docs =
        u32::try_from(chunks.len()).map_err(|_| "document count exceeds u32::MAX".to_owned())?;
    let tombstones_by_gen = load_tombstones_txt(&input_dir.join("tombstones.txt"))?;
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
    if mode == PackMode::FullText {
        flag_bits |= SrkFlags::HAS_BODY_CHUNKS;
    }
    let flags = SrkFlags::from_bits(flag_bits).ok_or_else(|| "invalid SrkFlags".to_owned())?;

    let tombstone_payload = encode_tombstone_bitset(num_docs, &local_deleted)
        .map_err(|e| format!("failed to encode inline tombstones: {e}"))?;
    let (ident_elem_count, ident_payload) = build_identifier_inverted(&chunks);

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
            payload: build_dense_coarse(&chunks, dense_dim),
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
            payload: build_compact_metadata(&chunks),
        },
    ];

    if mode == PackMode::FullText {
        sections.push(SrkSectionInput {
            kind: SectionKind::BodyChunks,
            flags: 0,
            elem_count: u64::from(num_docs),
            payload: build_body_chunks(&chunks),
        });
    }

    let srk_bytes = SrkBuilder::build_pack(
        &SrkPackMeta {
            flags,
            num_docs,
            dense_dim,
            dense_quant: DenseQuant::Binary1b,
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
        "built {} (gen_id={gen_id}, docs={num_docs}, mode={}, bytes={})",
        out_path.display(),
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

    if json_output {
        let elapsed_ms = (report.elapsed_micros as f64) / 1000.0;
        println!(
            "{{\"pack_id_hash\":\"{:016x}\",\"model_id_hash\":\"{:016x}\",\"base_docs\":{},\"delta_count\":{},\"delta_docs\":{},\"deleted_docs\":{},\"live_docs\":{},\"compaction_needed\":{},\"elapsed_us\":{},\"elapsed_ms\":{elapsed_ms:.3}}}",
            report.pack_id_hash,
            report.model_id_hash,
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

fn load_chunks(input_dir: &Path) -> Result<Vec<ChunkRecord>, String> {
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
            let updated_epoch_days = cols.get(2).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
            let scope_tag_id = cols.get(3).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
            out.push(ChunkRecord {
                doc_key: cols[0].to_owned(),
                text: cols[1].to_owned(),
                updated_epoch_days,
                scope_tag_id,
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
        out.push(ChunkRecord {
            doc_key,
            text,
            updated_epoch_days: 0,
            scope_tag_id: 0,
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

fn build_dense_coarse(chunks: &[ChunkRecord], dense_dim: u16) -> Vec<u8> {
    let byte_len = usize::from(dense_dim) / 8;
    let mut out = vec![0u8; chunks.len() * byte_len];
    for (doc_idx, chunk) in chunks.iter().enumerate() {
        let base = doc_idx * byte_len;
        let doc_bytes = &mut out[base..base + byte_len];
        for (i, slot) in doc_bytes.iter_mut().enumerate() {
            let mut input = Vec::with_capacity(chunk.text.len() + 12);
            input.extend_from_slice(&(i as u32).to_le_bytes());
            input.extend_from_slice(&xxh3_64(chunk.doc_key.as_bytes()).to_le_bytes());
            input.extend_from_slice(chunk.text.as_bytes());
            *slot = (xxh3_64(&input) & 0xFF) as u8;
        }
    }
    out
}

fn build_identifier_inverted(chunks: &[ChunkRecord]) -> (u64, Vec<u8>) {
    let mut postings_map: BTreeMap<u64, BTreeMap<u32, bool>> = BTreeMap::new();
    for (doc_idx, chunk) in chunks.iter().enumerate() {
        let doc_id = doc_idx as u32;
        for ident in extract_query_identifiers(&chunk.text) {
            for (term, is_exact) in expand_symbol_index_terms(&ident) {
                let h = xxh3_64(term.as_bytes());
                let doc_entry = postings_map
                    .entry(h)
                    .or_default()
                    .entry(doc_id)
                    .or_insert(false);
                if is_exact {
                    *doc_entry = true;
                }
            }
        }
    }

    let mut postings_blob = Vec::new();
    let mut ident_entries = Vec::with_capacity(postings_map.len());
    for (hash_u64, doc_hits) in postings_map {
        let postings_off = postings_blob.len() as u64;
        let df = doc_hits.len() as u32;
        for (doc_id, is_exact) in doc_hits {
            let encoded = (doc_id << 1) | u32::from(is_exact);
            postings_blob.extend_from_slice(&encoded.to_le_bytes());
        }
        ident_entries.push(IdentEntry {
            hash_u64,
            postings_off,
            df,
        });
    }

    let elem_count = ident_entries.len() as u64;
    let index = IdentIndex::from_hashed_entries(&mut ident_entries);
    let mut index_bytes = index.to_bytes();
    let index_len = index_bytes.len() as u64;

    let mut payload = Vec::with_capacity(8 + index_bytes.len() + postings_blob.len());
    payload.extend_from_slice(&index_len.to_le_bytes());
    payload.append(&mut index_bytes);
    payload.extend_from_slice(&postings_blob);
    (elem_count, payload)
}

fn build_compact_metadata(chunks: &[ChunkRecord]) -> Vec<u8> {
    let mut out = Vec::with_capacity(chunks.len() * 16);
    for (doc_idx, chunk) in chunks.iter().enumerate() {
        let doc_key_hash = xxh3_64(chunk.doc_key.as_bytes());
        let frame_id = (doc_idx / 64) as u32;
        let local_idx = (doc_idx % 64) as u32;
        let frame_id_and_idx = (frame_id << 8) | local_idx;
        out.extend_from_slice(&doc_key_hash.to_le_bytes());
        out.extend_from_slice(&chunk.updated_epoch_days.to_le_bytes());
        out.extend_from_slice(&chunk.scope_tag_id.to_le_bytes());
        out.extend_from_slice(&frame_id_and_idx.to_le_bytes());
    }
    out
}

fn build_body_chunks(chunks: &[ChunkRecord]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in chunks {
        let len = chunk.text.len() as u32;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(chunk.text.as_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use seark_core::srk_format::SrkView;
    use std::time::{SystemTime, UNIX_EPOCH};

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
    fn cli_pack_build_modes_and_verify_bundle() {
        let dir = temp_dir("e2e");
        let base_in = dir.join("base_in");
        let delta_in = dir.join("delta_in");
        fs::create_dir_all(&base_in).expect("base_in");
        fs::create_dir_all(&delta_in).expect("delta_in");

        fs::write(
            base_in.join("chunks.tsv"),
            "https://doc.rust-lang.org/std/vec/struct.Vec.html#method.push\tstd::vec::Vec::push E0597 --locked\t20001\t1\nhttps://doc.rust-lang.org/std/net/struct.Ipv4Addr.html\tstd::net::Ipv4Addr EINVAL\t20002\t2\n",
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
            "--pack-id".into(),
            "rust-std".into(),
            "--dense-dim".into(),
            "512".into(),
        ])
        .expect("build base embed");
        let embed_bytes = fs::read(&base_embed).expect("read embed");
        let embed_view = SrkView::parse(&embed_bytes).expect("parse embed");
        assert!(!embed_view.header().flags.has_body_chunks());
        assert!(
            embed_view
                .section_slice(SectionKind::BodyChunks)
                .unwrap()
                .is_none()
        );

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

        let _ = fs::remove_dir_all(&dir);
    }
}
