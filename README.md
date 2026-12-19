# seark

Clean-room, local-first (L1) sparse-dense hybrid search & MCP grounding engine written in **Rust Edition 2024** (`MIT OR Apache-2.0`).

`seark` queries signed, 64-byte-aligned zero-copy binary index packs (`.srk`) locally via read-only Copy-on-Write mappings without scraping external search engine HTML SERPs, and fetches only top grounded URLs under strict SSRF and session-allowlist proofs.

## Architecture & TCB Separation

| Crate | `unsafe` Policy | Role |
| :--- | :--- | :--- |
| `seark-core` | `#![forbid(unsafe_code)]` + Kani P1–P6 | `.srk` v1 parser & 64B-aligned builder (P1), `tombstones.bin` overlay & `LiveDocRef` witness (P2), Block-Max WAND & zero-copy Sections 4/5/6/7 codecs (P3), Q0.16 fixed-point 3-channel score fusion & `scope_tag_id` filter (P4), strict global-unicast IPv4/IPv6 SSRF guard `ApprovedAddr` & `VerifiedHost` (P5), MCP `SessionApprovedUrl` witness (P6), pure-Rust BLAKE3 / CRC32C / XXH3_64, IEEE 754 `f16` RNE, RaBitQ 4-bit LUT ADC & SQ4 fine quantization |
| `seark-mmap` | Minimal OS FFI (`os-mmap` feature) | Unix `mmap(PROT_READ, MAP_PRIVATE)` and Windows `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_COPY)`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` using 64B-aligned `AlignedBuf` |
| `seark-simd` | Minimal `std::arch` (`simd` feature) | Runtime-dispatched `x86_64` (AVX2 `_mm256_shuffle_epi8` / `_mm256_maddubs_epi16` / POPCNT) and `aarch64` (NEON `vqtbl1q_u8` / `vmull_s8`) kernels bit-identical to `seark_core`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` |
| `seark-io` | `#![forbid(unsafe_code)]` | Privilege-free 3-OS atomic `ACTIVE_REV` pointer switching, zero-copy `base.srk` + `delta-NNNN.srk` + `tombstones.bin` bundle verification & `< 1 ms` cold mount, clean-room official `rustdoc` HTML ingester, and opt-in `--workspace-hints` lockfile resolver |
| `seark-cli` | `#![forbid(unsafe_code)]` | `seark` single static binary (`pack build`, `pack tombstones`, `verify`, `search`, `bench`) with zero C/OpenSSL dependencies |

See [`docs/SPEC.md`](docs/SPEC.md) for the complete v0.2 Clean-Room Design Specification.

## Quick Start (Milestone 0 & Milestone 1)

```bash
# Build & run full test suite (including 12,000-case bounds/mutation property tests)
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

# Run canonical 28-query Rust stdlib Hit@5 & p50/p95/p99 latency benchmark
cargo run --release -p seark-cli -- bench ./rust-std.srk --iters 5

# Full BLAKE3 + CRC32C cryptographic & structural bundle verification
cargo run --release -p seark-cli -- verify ./rust-std.srk --json
```

## Formal Verification (Kani)

```bash
cargo kani -p seark-core
```

## License

Licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))

at your option.
