// SPDX-License-Identifier: MIT OR Apache-2.0
//! Identifier extraction, symbol suffix expansion, Q0.16 identifier scoring,
//! and compact 2-stage 16-bit prefix lookup table (`IdentIndex`).

use crate::fusion::ScoreQ16;
use crate::hash::xxh3_64;
use crate::phonetic::{
    ascii_consonant_skeletons, extract_katakana_phonetic_keys, phonetic_term_key,
};

/// Weight applied to suffix-only identifier matches (`0.70` in Q0.16).
pub const SUFFIX_MATCH_WEIGHT_Q16: u64 = 45_875;

const PREFIX_BUCKETS: usize = 65_536;
const PREFIX_OFFSETS_LEN: usize = PREFIX_BUCKETS + 1;
const ENTRY_BYTE_LEN: usize = 20;
const MAGIC: &[u8; 4] = b"SIDX";

/// Extracts compound identifiers (`::`, `.`, `_`, `-`), CLI flags (`--flag`),
/// compiler/POSIX error codes (`E0597`, `EINVAL`), and cross-script Katakana
/// consonant-skeleton keys (`ph:<skeleton>`) from a query string.
pub fn extract_query_identifiers(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_tok in query.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '?' | '!'
            )
        });
        let tok = tok.trim_end_matches('.');
        if tok.is_empty() {
            continue;
        }
        if is_identifier_token(tok) {
            let lower = tok.to_ascii_lowercase();
            if !out.contains(&lower) {
                out.push(lower);
            }
        }
    }
    for ph_key in extract_katakana_phonetic_keys(query) {
        if !out.contains(&ph_key) {
            out.push(ph_key);
        }
    }
    out
}

fn is_identifier_token(tok: &str) -> bool {
    if tok.starts_with("--")
        && tok.len() > 2
        && tok[2..]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return true;
    }
    if tok.contains("::") || tok.contains('_') || tok.contains('.') {
        return tok.bytes().any(|b| b.is_ascii_alphanumeric());
    }
    if tok.contains('-')
        && !tok.starts_with('-')
        && !tok.ends_with('-')
        && tok.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return true;
    }
    if tok.len() >= 4 && tok.starts_with('E') && tok[1..].bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if tok.len() >= 3
        && tok
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && tok.bytes().any(|b| b.is_ascii_uppercase())
    {
        return true;
    }
    false
}

/// Expands a symbol path into `(normalized_term, is_exact_path)` pairs.
pub fn expand_symbol_index_terms(symbol_path: &str) -> Vec<(String, bool)> {
    let norm = symbol_path.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return Vec::new();
    }

    let mut out = vec![(norm.clone(), true)];
    let sep = if norm.contains("::") {
        Some("::")
    } else if norm.contains('.') {
        Some(".")
    } else {
        None
    };

    if let Some(sep) = sep {
        let segs: Vec<&str> = norm.split(sep).filter(|s| !s.is_empty()).collect();
        let n = segs.len();
        for take in 1..=2 {
            if n > take {
                let suffix = segs[n - take..].join(sep);
                if !out.iter().any(|(existing, _)| existing == &suffix) {
                    out.push((suffix, false));
                }
            }
        }
    }

    out
}

/// Generates cross-script consonant-skeleton terms (`("ph:<skeleton>", is_leaf_exact)`)
/// for a symbol path so Japanese Katakana queries match qualified code symbols in Section 5.
#[must_use]
pub fn expand_symbol_phonetic_terms(symbol_path: &str) -> Vec<(String, bool)> {
    let trimmed = symbol_path.trim();
    if trimmed.is_empty() || trimmed.starts_with("--") {
        return Vec::new();
    }
    let segs: Vec<&str> = trimmed
        .split([':', '.', '/', '-'])
        .filter(|s| !s.is_empty())
        .collect();
    if segs.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<(String, bool)> = Vec::new();
    let last_idx = segs.len() - 1;
    for (idx, seg) in segs.iter().enumerate() {
        let is_leaf = idx == last_idx;
        for skel in ascii_consonant_skeletons(seg) {
            let key = phonetic_term_key(&skel);
            if let Some(existing) = out.iter_mut().find(|(k, _)| k == &key) {
                existing.1 |= is_leaf;
            } else {
                out.push((key, is_leaf));
            }
        }
        if seg.contains('_') {
            let subs: Vec<&str> = seg.split('_').filter(|s| s.len() >= 2).collect();
            for &sub in &subs {
                for skel in ascii_consonant_skeletons(sub) {
                    let key = phonetic_term_key(&skel);
                    if !out.iter().any(|(k, _)| k == &key) {
                        out.push((key, is_leaf));
                    }
                }
            }
            for win in subs.windows(2) {
                let joined = format!("{}{}", win[0], win[1]);
                for skel in ascii_consonant_skeletons(&joined) {
                    let key = phonetic_term_key(&skel);
                    if !out.iter().any(|(k, _)| k == &key) {
                        out.push((key, is_leaf));
                    }
                }
            }
        }
    }
    out
}

/// Computes Q0.16 identifier match score: `65_536` per exact hit, `45_875`
/// (`0.70`) per suffix-only hit, averaged over `total_query_idents`.
#[inline]
pub const fn score_identifier_matches(
    total_query_idents: usize,
    exact_hits: usize,
    suffix_hits: usize,
) -> ScoreQ16 {
    if total_query_idents == 0 {
        return ScoreQ16::ZERO;
    }
    let exact_capped = if exact_hits > total_query_idents {
        total_query_idents
    } else {
        exact_hits
    };
    let rem = total_query_idents - exact_capped;
    let suffix_capped = if suffix_hits > rem { rem } else { suffix_hits };

    let total: u128 = (exact_capped as u128) * (ScoreQ16::MAX_RAW as u128)
        + (suffix_capped as u128) * (SUFFIX_MATCH_WEIGHT_Q16 as u128);
    let avg = total / (total_query_idents as u128);
    ScoreQ16::new_clamped(avg as u32)
}

/// Entry in the 2-stage identifier hash lookup table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdentEntry {
    pub hash_u64: u64,
    pub postings_off: u64,
    pub df: u32,
}

/// Compact 2-stage 16-bit prefix lookup table mapping identifier hashes to
/// postings offsets and document frequencies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentIndex {
    pub prefix_offsets: Vec<u32>,
    pub entries: Vec<IdentEntry>,
}

impl IdentIndex {
    /// Builds an `IdentIndex` from unsorted `(ident_string, postings_off, df)` items.
    pub fn build(raw_entries: &[(String, u64, u32)]) -> Self {
        let mut entries: Vec<IdentEntry> = raw_entries
            .iter()
            .map(|(s, postings_off, df)| IdentEntry {
                hash_u64: xxh3_64(s.to_ascii_lowercase().as_bytes()),
                postings_off: *postings_off,
                df: *df,
            })
            .collect();
        Self::from_hashed_entries(&mut entries)
    }

    /// Builds an `IdentIndex` from pre-hashed entries.
    pub fn from_hashed_entries(entries: &mut [IdentEntry]) -> Self {
        entries.sort_unstable_by_key(|e| e.hash_u64);
        let mut prefix_offsets = vec![0u32; PREFIX_OFFSETS_LEN];
        for e in entries.iter() {
            let bucket = (e.hash_u64 >> 48) as usize;
            prefix_offsets[bucket + 1] += 1;
        }
        for i in 1..PREFIX_OFFSETS_LEN {
            prefix_offsets[i] += prefix_offsets[i - 1];
        }
        Self {
            prefix_offsets,
            entries: entries.to_vec(),
        }
    }

    /// Looks up a normalized identifier by hash inside its 16-bit prefix bucket.
    pub fn lookup(&self, ident: &str) -> Option<IdentEntry> {
        let h = xxh3_64(ident.to_ascii_lowercase().as_bytes());
        self.lookup_hash(h)
    }

    /// Looks up a precomputed 64-bit identifier hash.
    pub fn lookup_hash(&self, hash_u64: u64) -> Option<IdentEntry> {
        if self.prefix_offsets.len() != PREFIX_OFFSETS_LEN {
            return None;
        }
        let bucket = (hash_u64 >> 48) as usize;
        let start = self.prefix_offsets[bucket] as usize;
        let end = self.prefix_offsets[bucket + 1] as usize;
        if end > self.entries.len() || start > end {
            return None;
        }
        let slice = &self.entries[start..end];
        let idx = slice.binary_search_by_key(&hash_u64, |e| e.hash_u64).ok()?;
        Some(slice[idx])
    }

    /// Serializes the index into a deterministic little-endian byte buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let total = 4 + 4 + PREFIX_OFFSETS_LEN * 4 + self.entries.len() * ENTRY_BYTE_LEN;
        let mut buf = Vec::with_capacity(total);
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for &off in &self.prefix_offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        for e in &self.entries {
            buf.extend_from_slice(&e.hash_u64.to_le_bytes());
            buf.extend_from_slice(&e.postings_off.to_le_bytes());
            buf.extend_from_slice(&e.df.to_le_bytes());
        }
        buf
    }

    /// Deserializes and validates an `IdentIndex` from little-endian bytes.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let header_len = 4 + 4 + PREFIX_OFFSETS_LEN * 4;
        if bytes.len() < header_len || &bytes[..4] != MAGIC {
            return None;
        }
        let entry_count = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
        let expected_len = header_len.checked_add(entry_count.checked_mul(ENTRY_BYTE_LEN)?)?;
        if bytes.len() != expected_len {
            return None;
        }

        let mut prefix_offsets = Vec::with_capacity(PREFIX_OFFSETS_LEN);
        let mut cursor = 8;
        for _ in 0..PREFIX_OFFSETS_LEN {
            let off = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().ok()?);
            prefix_offsets.push(off);
            cursor += 4;
        }
        if prefix_offsets[PREFIX_OFFSETS_LEN - 1] as usize != entry_count {
            return None;
        }

        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let hash_u64 = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().ok()?);
            let postings_off = u64::from_le_bytes(bytes[cursor + 8..cursor + 16].try_into().ok()?);
            let df = u32::from_le_bytes(bytes[cursor + 16..cursor + 20].try_into().ok()?);
            entries.push(IdentEntry {
                hash_u64,
                postings_off,
                df,
            });
            cursor += ENTRY_BYTE_LEN;
        }

        Some(Self {
            prefix_offsets,
            entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_idents_and_expand_paths() {
        let idents = extract_query_identifiers(
            "How does std::net::Ipv4Addr work with --no-verify, E0597, EINVAL, max-retry, and foo_bar?",
        );
        assert_eq!(
            idents,
            vec![
                "std::net::ipv4addr",
                "--no-verify",
                "e0597",
                "einval",
                "max-retry",
                "foo_bar",
            ]
        );

        let expanded = expand_symbol_index_terms("std::net::Ipv4Addr");
        assert_eq!(
            expanded,
            vec![
                ("std::net::ipv4addr".to_string(), true),
                ("ipv4addr".to_string(), false),
                ("net::ipv4addr".to_string(), false),
            ]
        );

        let dot_expanded = expand_symbol_index_terms("pkg.sub.Type.method");
        assert_eq!(dot_expanded.len(), 3);
        assert_eq!(dot_expanded[0], ("pkg.sub.type.method".to_string(), true));
        assert_eq!(dot_expanded[1], ("method".to_string(), false));
        assert_eq!(dot_expanded[2], ("type.method".to_string(), false));
    }

    #[test]
    fn identifier_scoring_and_roundtrip_index() {
        assert_eq!(score_identifier_matches(0, 0, 0), ScoreQ16::ZERO);
        assert_eq!(score_identifier_matches(2, 2, 0), ScoreQ16::ONE);
        assert_eq!(
            score_identifier_matches(2, 1, 1),
            ScoreQ16::new_clamped(55_705)
        );

        let raw = vec![
            ("std::net::ipv4addr".to_string(), 128, 4),
            ("EINVAL".to_string(), 512, 9),
            ("--dry-run".to_string(), 1024, 2),
        ];
        let idx = IdentIndex::build(&raw);
        let bytes = idx.to_bytes();
        let decoded = IdentIndex::from_bytes(&bytes).expect("valid index bytes");
        assert_eq!(idx, decoded);

        let hit = decoded.lookup("einval").expect("must find einval");
        assert_eq!(hit.postings_off, 512);
        assert_eq!(hit.df, 9);
        assert!(decoded.lookup("missing_symbol").is_none());
        assert!(IdentIndex::from_bytes(&bytes[..bytes.len() - 1]).is_none());
    }
}
