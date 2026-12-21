# seark

Clean-room, local-first (L1) sparse-dense hybrid search & MCP grounding engine written in **Rust Edition 2024** (`MIT OR Apache-2.0`).

`seark` queries signed, 64-byte-aligned zero-copy binary index packs (`.srk`) locally via read-only Copy-on-Write mappings without scraping external search engine HTML SERPs, and serves grounded chunks or P5/P6-verified pages through an embedded dual-transport (`--stdio` / `--http`) MCP server.

- **Official Signed Pack Registry**: [`mikan-919/seark-registry`](https://github.com/mikan-919/seark-registry) (Ed25519 Minisign `catalog.toml.minisig`, pinned public key `SEARK001`)
- **Official `.srk` Artifact Store**: [`huggingface.co/datasets/mikan-919/seark-packs`](https://huggingface.co/datasets/mikan-919/seark-packs) (immutable 40-char Git commit `hf_rev` + 32-byte BLAKE3 verification)

## Quick Start (Remote Registry Direct Sync)

```bash
# 1. Discover remotely available packs in seark-registry
seark registry list

# 2. Fetch, Ed25519-verify, and BLAKE3-audit packs from Hugging Face Hub into your local store
seark sync rust-std
seark sync seark

# 3. Run 3-channel L1 hybrid search (English or space-free Japanese Katakana cross-script)
seark search "std::vec::Vec::retain"
seark search "ハッシュマップのエントリ" --packs rust-std
seark search "ベクタの要素をリテインする" --packs rust-std --budget-tokens 160 --compact-context
seark search "全く無関係なカレーライスのレシピ" --packs rust-std --passthrough

# 4. Incrementally index your live local Git worktree (Tier-1 3-generation LSM) & search in English or Katakana
seark workspace sync
seark search "コンパクトパックマウント" --workspace-code --budget-tokens 200

# 5. Opt-in L2 parallel JSON meta-search (zero HTML scraping: wikipedia [auto EN/JA], crates-io, github-repos, hn-algolia, brave, tavily, serper, exa)
seark l2 status
seark l2 search "RaBitQ vector quantization" --budget-tokens 200
seark search "量子誤り訂正符号の表面符号" --l2 auto --budget-tokens 220

# 6. Fetch & extract a grounded external HTML section over Pure-Rust rustls + P5 SSRF guard
seark fetch "https://doc.rust-lang.org/std/vec/struct.Vec.html#method.push" --max-chars 800

# 7. Launch embedded MCP server (--stdio or --http 127.0.0.1:29484) with live worktree LSM + L0 memory (+ optional --l2 auto)
seark mcp --stdio --workspace-code --workspace-hints
```

## MCP Client Configuration (Claude Code / Codex / Desktop)

```json
{
  "mcpServers": {
    "seark": {
      "command": "seark",
      "args": ["mcp", "--stdio", "--workspace-code", "--workspace-hints"]
    }
  }
}
```

Exposed MCP tools (10 verified tools):
- `seark_search`: 4-tier L0 + Tier-1 Workspace LSM + Tier-2 Reference Pack + Opt-in L2 JSON Meta-Aggregator hybrid search across verified `.smem` working memory, live local Git worktree `.srk` generations, signed reference `.srk` packs, and optional external JSON APIs (`l2_mode: "off" | "auto" | "always"`)—with zero-dictionary Katakana ↔ ASCII consonant-skeleton cross-script retrieval, strict token-budget packing (`budget_tokens`), low-confidence `0`-token `passthrough` (`min_score_q16`), per-session delivered-chunk deduplication (`dedup_session`), automatic 250 ms debounced live worktree delta sync, and P6 LRU allowlist registration.
- `seark_read_chunk`: Offline P2/P8-verified chunk retrieval by `(pack_id_hash, gen_id, local_doc_id)` or `url` across L0 working memory, live Tier-1 worktree packs (`seark://workspace/...`), and Tier-2 `.srk` packs.
- `seark_read_page`: P6 `SessionApprovedUrl`-gated grounding reader with optional `budget_tokens` cap; serves live workspace files (`verified_workspace_code`) and `full_text` `.srk` chunks (`verified_local_pack`) offline in `< 1 ms` or falls back to P5 SSRF-guarded HTTPS fetching (`untrusted_external`).
- `seark_pack_status`: Reports active mounted `.srk` packs, Tier-1 `workspace_lsm` revision/delta status, L0 working-memory stats, `l2_aggregator` readiness, document counts, and 15% compaction flags.
- `seark_memory_save` / `seark_memory_delete` / `seark_memory_status` / `seark_memory_promote`: Autonomous L0 working memory (`.smem` v1) with deterministic Q0.16 TTL decay, hit-count reinforcement, and lossless promotion into `.srk` base/delta store revisions (`delta-NNNN.srk` + `(url, anchor)` `tombstones.bin`).
- `seark_workspace_sync`: Incrementally synchronizes the configured local Git worktree into a Tier-1 LSM `.srk` bundle (`.swst` v1 manifest + `base.srk` + `delta-NNNN.srk` + complement `tombstones.bin` + automatic 15% lossless compaction) and hot-reloads it in place without restarting the MCP server.
- `seark_l2_search`: Parallel non-scraping structured JSON meta-search (`wikipedia` [auto EN/JA], `crates-io`, `github-repos`, `hn-algolia`, plus keyed `brave` / `tavily` / `serper` / `exa` / `custom-json`) with Kani P10-verified Q0.16 Weighted RRF consensus fusion, P7 token-budget packing, P6 allowlist registration, and optional L0 `.smem` caching.

## Architecture & TCB Separation

| Crate | `unsafe` Policy | Role |
| :--- | :--- | :--- |
| `seark-core` | `#![forbid(unsafe_code)]` + Kani P1–P10 (`std`-only) | `.srk` v1 parser & 64B-aligned builder (P1), `tombstones.bin` overlay & `LiveDocRef` witness (P2), Block-Max WAND & zero-copy Sections 4/5/6/7 codecs (P3), Q0.16 fixed-point 3-channel score fusion & `scope_tag_id` filter (P4), strict global-unicast IPv4/IPv6 SSRF guard `ApprovedAddr` & `VerifiedHost` (P5), MCP `SessionApprovedUrl` witness (P6), deterministic token-budget packer & `0`-token passthrough / session-dedup kernel (P7), autonomous L0 working memory `.smem` v1 with Q0.16 TTL decay, `LiveMemoryRef` witness & `.srk` delta promotion (P8), live worktree `.swst` v1 manifest, multi-language symbol chunker, complement tombstone synthesis & gap-free post-compaction remap kernel (P9), opt-in L2 confidence gate, zero-float Q0.16 Weighted RRF consensus kernel & local-provenance URL dedup merger (P10), RFC 8259 JSON codec, zero-dictionary Katakana ↔ ASCII consonant-skeleton cross-script tokenizer, lossless `.srk` compaction, pure-Rust BLAKE3 / CRC32C / XXH3_64 / SHA-512 / RFC 8032 Ed25519 & Minisign, IEEE 754 `f16` RNE, RaBitQ 4-bit LUT ADC & SQ4 fine quantization |
| `seark-mmap` | Minimal OS FFI (`os-mmap` feature) | Unix `mmap(PROT_READ, MAP_PRIVATE)` and Windows `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_COPY)`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` using 64B-aligned `AlignedBuf` |
| `seark-simd` | Minimal `std::arch` (`simd` feature) | Runtime-dispatched `x86_64` (AVX2 `_mm256_shuffle_epi8` / `_mm256_maddubs_epi16` / POPCNT) and `aarch64` (NEON `vqtbl1q_u8` / `vmull_s8`) kernels bit-identical to `seark_core`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` |
| `seark-io` | `#![forbid(unsafe_code)]` | Pure-Rust `rustls` (`rustls-rustcrypto` + `webpki-roots`, zero C/OpenSSL) HTTPS transport with explicit `ApprovedAddr` TCP / `VerifiedHost` SNI separation, parallel non-scraping L2 JSON search aggregator (`l2_providers`), Ed25519-verified `seark-registry` + Hugging Face Hub 40-char `hf_rev` sync, `.gitignore`-aware incremental Live Git Worktree 3-Tier LSM synchronizer (`worktree_sync`), atomic `.smem` working-memory store, monotonic `catalog_epoch` anti-rollback, privilege-free 3-OS atomic `ACTIVE_REV` switching, RFC 9309 `robots.txt`, clean-room `rustdoc` HTML ingester, and `--workspace-hints` lockfile resolver |
| `seark-cli` | `#![forbid(unsafe_code)]` | Single static `seark` binary (`registry`, `sync`, `workspace`, `memory`, `l2`, `search`, `mcp`, `fetch`, `pack build`, `pack compact`, `pack tombstones`, `pack upsert-tombstones`, `pack sign-catalog`, `verify`, `bench`) |

See [`docs/SPEC.md`](docs/SPEC.md) for the v0.2 Clean-Room Design Specification.

## Building & Publishing Custom `.srk` Packs

```bash
# Build a local rustdoc HTML directory into a full_text RaBitQ + SQ4 .srk pack
seark pack build \
  --rustdoc-html "$(rustc --print sysroot)/share/doc/rust/html/std" \
  --out ./rust-std.srk \
  --mode full_text \
  --quant rabitq \
  --fine-sq4 \
  --pack-id rust-std \
  --scope-tag rust-std \
  --url-prefix https://doc.rust-lang.org/std/

# Compact base + delta overlays + tombstones into a fresh generation-0 base.srk (when >15% threshold)
seark pack compact ./base.srk \
  --delta ./delta-0001.srk --tombstones ./tombstones.bin \
  --out ./compacted.srk --if-needed

# Sign a registry catalog.toml with an Ed25519 seed
seark pack sign-catalog --seed-hex <64hex> --key-id SEARK001 \
  --in ./catalog.toml --out ./catalog.toml.minisig
```

## Measured Performance (Official Rust `std` Corpus, ~63.4k Chunks)

| Operation | Measured Result | Notes |
| :--- | :--- | :--- |
| Cold CoW `mmap` mount (`ACTIVE_REV`) | **0.034 – 0.041 ms** | Zero heap index deserialization |
| 3-channel L1 hybrid search (`--top-k 5`) | **p50 4.54 ms / p95 6.70 ms** | `Hit@5 = 92.86%` across canonical English stdlib suite |
| Katakana ↔ ASCII cross-script search (`rust-std`) | **4.4 – 8.5 ms** (`0` dict / `0` neural weights) | Space-free Japanese queries (`"ハッシュマップのエントリ"`, `"ベクタの要素をリテインする"`) hit English stdlib directly |
| Lossless binary compaction (`63,791 -> 53,791` docs) | **1.554 s** | Zero re-quantization loss; automatic `(url, anchor)` upsert dedup |
| Remote HTTPS `seark-registry` + HF `rust-std` sync (~40.4 MiB) | **~5 – 6 s** (local mirror **253 ms**) | Ed25519 Minisign + full BLAKE3 + section CRC32C + atomic `ACTIVE_REV` |
| Kani bounded model checking (`cargo kani -p seark-core`) | **20 / 20 harnesses verified** | Proof Obligations P1–P10 (`0` failures) |

## Verification & Testing

```bash
cargo test --workspace
cargo test --workspace --no-default-features
cargo kani -p seark-core
```

## License

Licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))

at your option.
