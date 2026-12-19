# seark

Clean-room, local-first (L1) sparse-dense hybrid search & MCP grounding engine written in **Rust Edition 2024** (`MIT OR Apache-2.0`).

`seark` queries signed, 64-byte-aligned zero-copy binary index packs (`.srk`) locally via read-only Copy-on-Write mappings without scraping external search engine HTML SERPs, and fetches only top grounded URLs under strict SSRF and session-allowlist proofs.

## Architecture & TCB Separation

| Crate | `unsafe` Policy | Role |
| :--- | :--- | :--- |
| `seark-core` | `#![forbid(unsafe_code)]` + Kani P1–P6 | `.srk` v1 parser & 64B-aligned builder (P1), `tombstones.bin` overlay & `LiveDocRef` witness (P2), Block-Max WAND (P3), Q0.16 fixed-point score fusion & `scope_tag_id` filter (P4), strict global-unicast IPv4/IPv6 SSRF guard `ApprovedAddr` & `VerifiedHost` (P5), MCP `SessionApprovedUrl` witness (P6), pure-Rust BLAKE3 / CRC32C / XXH3_64 & scalar dense kernels |
| `seark-mmap` | Minimal OS FFI (`os-mmap` feature) | Unix `mmap(PROT_READ, MAP_PRIVATE)` and Windows `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_COPY)`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` using 64B-aligned `AlignedBuf` |
| `seark-simd` | Minimal `std::arch` (`simd` feature) | Runtime-dispatched `x86_64` (AVX2 / POPCNT) and `aarch64` (NEON) kernels bit-identical to `seark_core::dense_scalar`; `--no-default-features` compiles under `#![forbid(unsafe_code)]` |
| `seark-io` | `#![forbid(unsafe_code)]` | Privilege-free 3-OS atomic `ACTIVE_REV` pointer switching and zero-copy `base.srk` + `delta-NNNN.srk` + `tombstones.bin` bundle verification |
| `seark-cli` | `#![forbid(unsafe_code)]` | `seark` single static binary (`pack build`, `pack tombstones`, `verify`) with zero C/OpenSSL dependencies |

See [`docs/SPEC.md`](docs/SPEC.md) for the complete v0.2 Clean-Room Design Specification.

## Quick Start (Milestone 0)

```bash
# Build & run full test suite (including 12,000-case bounds/mutation property tests)
cargo test --workspace
cargo test --workspace --no-default-features

# Build base.srk, delta-0001.srk, and tombstones.bin, then zero-copy verify (< 10 ms)
cargo run --release -p seark-cli -- pack build \
  --input ./sample_base --out ./base.srk --mode full_text --pack-id rust-std --gen-id 0

cargo run --release -p seark-cli -- pack build \
  --input ./sample_delta --out ./delta-0001.srk --mode full_text --pack-id rust-std --gen-id 1

cargo run --release -p seark-cli -- pack tombstones \
  --pack-id rust-std --seq 1 --spec "0:2:0;1:1:" --out ./tombstones.bin

cargo run --release -p seark-cli -- verify ./base.srk \
  --delta ./delta-0001.srk --tombstones ./tombstones.bin --json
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
