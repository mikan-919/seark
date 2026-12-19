# seark

Clean-room, local-first (L1) sparse-dense hybrid search & MCP grounding engine written in **Rust Edition 2024** (`MIT OR Apache-2.0`).

`seark` queries signed, 64-byte-aligned zero-copy binary index packs (`.srk`) locally via read-only Copy-on-Write mappings without scraping external search engine HTML SERPs, and serves grounded chunks or P5/P6-verified pages through an embedded dual-transport (`--stdio` / `--http`) MCP server.

## Architecture & TCB Separation

| Crate | `unsafe` Policy | Role |
| :--- | :--- | :--- |
| `seark-core` | `#![forbid(unsafe_code)]` + Kani P1–P6 | `.srk` v1 parser & 64B-aligned builder (P1), `tombstones.bin` overlay & `LiveDocRef` witness (P2), Block-Max WAND & zero-copy Sections 4/5/6/7 codecs (P3), Q0.16 fixed-point 3-channel score fusion & `scope_tag_id` filter (P4), strict global-unicast IPv4/IPv6 SSRF guard `ApprovedAddr` & `VerifiedHost` (P5), MCP `SessionApprovedUrl` witness (P6), lossless `.srk` multi-generation compaction, pure-Rust BLAKE3 / CRC32C / XXH3_64 / SHA-512 / RFC 8032 Ed25519 & Minisign, IEEE 754 `f16` RNE, RaBitQ 4-bit LUT ADC & SQ4 fine quantization |
| `seark-mmap` | Minimal OS FFI (`os-mmap` feature) | Unix `mmap(PROT_READ, MAP_PRIVATE)` and Windows `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_COPY)`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` using 64B-aligned `AlignedBuf` |
| `seark-simd` | Minimal `std::arch` (`simd` feature) | Runtime-dispatched `x86_64` (AVX2 `_mm256_shuffle_epi8` / `_mm256_maddubs_epi16` / POPCNT) and `aarch64` (NEON `vqtbl1q_u8` / `vmull_s8`) kernels bit-identical to `seark_core`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` |
| `seark-io` | `#![forbid(unsafe_code)]` | Ed25519-verified `seark-registry` catalog/manifest sync, monotonic `catalog_epoch` anti-rollback, privilege-free 3-OS atomic `ACTIVE_REV` pointer switching, `< 1 ms` CoW pack mounting, P5 DNS-rebinding-resistant SSRF Grounding Fetcher + RFC 9309 `robots.txt`, clean-room official `rustdoc` HTML ingester, and opt-in `--workspace-hints` lockfile resolver |
| `seark-cli` | `#![forbid(unsafe_code)]` | `seark` single static binary (`pack build`, `pack compact`, `pack tombstones`, `pack upsert-tombstones`, `pack sign-catalog`, `sync`, `fetch`, `mcp`, `verify`, `search`, `bench`) with zero external or C/OpenSSL dependencies |

See [`docs/SPEC.md`](docs/SPEC.md) for the complete v0.2 Clean-Room Design Specification.

## Quick Start

```bash
# Build & run full test suite (default SIMD/mmap + 100% forbid(unsafe_code) fallback)
cargo test --workspace
cargo test --workspace --no-default-features

# Ingest an official local rustdoc HTML directory (e.g. Rust stdlib) into a RaBitQ + SQ4 .srk pack
cargo run --release -p seark-cli -- pack build \
  --rustdoc-html "$(rustc --print sysroot)/share/doc/rust/html/std" \
  --out ./rust-std.srk \
  --mode full_text \
  --quant rabitq \
  --fine-sq4 \
  --pack-id rust-std \
  --scope-tag rust-std

# Run 3-channel L1 hybrid search (Dense RaBitQ/SQ4 + Sparse BMW + Identifier exact/suffix)
cargo run --release -p seark-cli -- search "std::vec::Vec::push" \
  --packs ./rust-std.srk --workspace-hints --top-k 5

# Compact base + delta overlays + tombstones into a fresh generation-0 base.srk (when >15% threshold)
cargo run --release -p seark-cli -- pack compact ./base.srk \
  --delta ./delta-0001.srk --tombstones ./tombstones.bin \
  --out ./compacted.srk --if-needed

# Synchronize signed packs from a registry mirror into an atomic ACTIVE_REV local store
cargo run --release -p seark-cli -- sync \
  --registry ./registry-mirror --store ~/.local/share/seark/store \
  --pubkey "RWQ..." --require-signature --auto-compact

# Launch embedded MCP server (--stdio or --http 127.0.0.1:29484) enforcing P2 & P6 witnesses
cargo run --release -p seark-cli -- mcp --stdio --packs ./rust-std.srk --workspace-hints
```

## Formal Verification (Kani P1–P6)

```bash
cargo kani -p seark-core
```

## License

Licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))

at your option.
