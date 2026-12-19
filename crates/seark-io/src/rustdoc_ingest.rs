// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room official `rustdoc` HTML directory ingester.
//!
//! Deterministically walks a local `rustdoc` HTML tree (for example
//! `.../share/doc/rust/html/std`) and extracts dense, grounded top-level item
//! summary chunks and per-method / per-associated-item `#anchor` chunks using
//! only the Rust standard library.

#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::path::Path;

/// Default maximum character count per ingested chunk body.
pub const DEFAULT_MAX_BODY_CHARS: usize = 1_200;

/// Single grounded chunk extracted from a `rustdoc` HTML page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestedChunk {
    pub url: String,
    pub anchor: String,
    pub title: String,
    pub breadcrumb: String,
    pub doc_type: String,
    pub updated_epoch_days: u16,
    pub scope_tag: String,
    pub body_text: String,
}

/// Configuration for [`ingest_rustdoc_html_dir`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustdocIngestOptions {
    /// Base URL prefix prepended to each relative HTML path (no trailing slash required).
    pub url_prefix: String,
    /// Optional explicit root crate name (e.g. `"std"`). If `None`, inferred from
    /// `html_root`'s directory name when appropriate.
    pub root_crate: Option<String>,
    /// Scope tag stamped on every emitted chunk (e.g. `"rust-std-1.88"`).
    pub scope_tag: String,
    /// Freshness timestamp in days since Unix epoch.
    pub updated_epoch_days: u16,
    /// Optional cap on the number of HTML files read (in sorted relative-path order).
    pub max_files: Option<usize>,
    /// Optional cap on the total number of chunks emitted.
    pub max_chunks: Option<usize>,
    /// Maximum characters kept in `body_text` per chunk (default: `1_200`).
    pub max_body_chars: usize,
}

impl Default for RustdocIngestOptions {
    fn default() -> Self {
        Self {
            url_prefix: "https://doc.rust-lang.org/std".to_owned(),
            root_crate: None,
            scope_tag: "rust-std".to_owned(),
            updated_epoch_days: 0,
            max_files: None,
            max_chunks: None,
            max_body_chars: DEFAULT_MAX_BODY_CHARS,
        }
    }
}

/// Deterministically ingests a local `rustdoc` HTML directory into [`IngestedChunk`] records.
///
/// Walks `html_root` recursively (sorted by relative POSIX-style path), skipping
/// redirect stubs (`<meta http-equiv="refresh"`), `all.html`, `settings.html`,
/// `help.html`, `src/`, and asset directories such as `static.files/`.
pub fn ingest_rustdoc_html_dir(
    html_root: &Path,
    options: &RustdocIngestOptions,
) -> io::Result<Vec<IngestedChunk>> {
    if !html_root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "rustdoc HTML root is not a directory: {}",
                html_root.display()
            ),
        ));
    }

    let mut rel_paths = Vec::new();
    collect_html_files(html_root, html_root, &mut rel_paths)?;
    rel_paths.sort();

    if let Some(max_files) = options.max_files {
        rel_paths.truncate(max_files);
    }

    let url_prefix = options.url_prefix.trim_end_matches('/');
    let inferred_root = options
        .root_crate
        .as_deref()
        .or_else(|| html_root.file_name().and_then(|s| s.to_str()))
        .unwrap_or("");
    let max_body_chars = if options.max_body_chars == 0 {
        DEFAULT_MAX_BODY_CHARS
    } else {
        options.max_body_chars
    };

    let mut chunks = Vec::new();
    for rel_path in rel_paths {
        if let Some(max_chunks) = options.max_chunks
            && chunks.len() >= max_chunks
        {
            break;
        }

        let full_path = html_root.join(&rel_path);
        let Ok(raw_html) = fs::read_to_string(&full_path) else {
            continue;
        };
        if is_redirect_stub(&raw_html) {
            continue;
        }

        let page_chunks = extract_chunks_from_html(
            &raw_html,
            &rel_path,
            url_prefix,
            inferred_root,
            &options.scope_tag,
            options.updated_epoch_days,
            max_body_chars,
        );

        for chunk in page_chunks {
            chunks.push(chunk);
            if let Some(max_chunks) = options.max_chunks
                && chunks.len() >= max_chunks
            {
                return Ok(chunks);
            }
        }
    }

    Ok(chunks)
}

fn collect_html_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> io::Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        let file_type = entry.file_type()?;

        if file_type.is_dir() {
            if should_skip_dir(&name) {
                continue;
            }
            collect_html_files(root, &path, out)?;
        } else if file_type.is_file() {
            if should_skip_file(&name) {
                continue;
            }
            if let Ok(rel) = path.strip_prefix(root) {
                let rel_posix = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push(rel_posix);
            }
        }
    }
    Ok(())
}

fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "src" | "static.files" | "implementors" | "fonts")
}

fn should_skip_file(name: &str) -> bool {
    if !name.ends_with(".html") {
        return true;
    }
    matches!(name, "all.html" | "settings.html" | "help.html")
}

fn is_redirect_stub(html: &str) -> bool {
    let head_len = html.len().min(2048);
    let prefix = ascii_slice_prefix(html, head_len).to_ascii_lowercase();
    prefix.contains("<meta http-equiv=\"refresh\"") || prefix.contains("<meta http-equiv='refresh'")
}

fn ascii_slice_prefix(s: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedItemPath {
    doc_type: String,
    qualified_symbol: String,
    breadcrumb: String,
}

fn parse_rustdoc_item_path(rel_path: &str, root_crate: &str) -> Option<ParsedItemPath> {
    let parts: Vec<&str> = rel_path.split('/').filter(|p| !p.is_empty()).collect();
    let filename = *parts.last()?;
    let dir_parts = &parts[..parts.len().saturating_sub(1)];

    let (doc_type, item_name) = if filename == "index.html" {
        ("mod".to_owned(), None)
    } else {
        let stem = filename.strip_suffix(".html")?;
        let (kind, name) = stem.split_once('.')?;
        if kind.is_empty() || name.is_empty() {
            return None;
        }
        (kind.to_owned(), Some(name))
    };

    let mut module_segs: Vec<&str> = Vec::new();
    if !root_crate.is_empty() && dir_parts.first().copied() != Some(root_crate) {
        module_segs.push(root_crate);
    }
    module_segs.extend_from_slice(dir_parts);

    let breadcrumb = if module_segs.is_empty() {
        root_crate.to_owned()
    } else {
        module_segs.join("::")
    };

    let qualified_symbol = match item_name {
        Some(name) if !breadcrumb.is_empty() => format!("{breadcrumb}::{name}"),
        Some(name) => name.to_owned(),
        None => breadcrumb.clone(),
    };

    Some(ParsedItemPath {
        doc_type,
        qualified_symbol,
        breadcrumb,
    })
}

fn extract_chunks_from_html(
    raw_html: &str,
    rel_path: &str,
    url_prefix: &str,
    root_crate: &str,
    scope_tag: &str,
    updated_epoch_days: u16,
    max_body_chars: usize,
) -> Vec<IngestedChunk> {
    let Some(item) = parse_rustdoc_item_path(rel_path, root_crate) else {
        return Vec::new();
    };

    let url = if url_prefix.is_empty() {
        rel_path.to_owned()
    } else {
        format!("{url_prefix}/{rel_path}")
    };

    let sanitized = strip_noise_elements(raw_html);
    let mut chunks = Vec::new();

    // 1. Top-level item summary chunk (anchor = "").
    let top_boundary = find_first_member_section_offset(&sanitized).unwrap_or(sanitized.len());
    let top_region = &sanitized[..top_boundary];
    let decl_text = extract_item_decl(top_region);
    let summary_text = extract_first_docblock(top_region);

    let mut top_body_parts = Vec::new();
    if !item.qualified_symbol.is_empty() {
        top_body_parts.push(item.qualified_symbol.clone());
    }
    if let Some(decl) = decl_text
        && !decl.is_empty()
    {
        top_body_parts.push(decl);
    }
    if let Some(doc) = summary_text
        && !doc.is_empty()
    {
        top_body_parts.push(doc);
    }

    if !top_body_parts.is_empty() {
        chunks.push(IngestedChunk {
            url: url.clone(),
            anchor: String::new(),
            title: item.qualified_symbol.clone(),
            breadcrumb: item.breadcrumb.clone(),
            doc_type: item.doc_type.clone(),
            updated_epoch_days,
            scope_tag: scope_tag.to_owned(),
            body_text: truncate_chars(&top_body_parts.join("\n"), max_body_chars),
        });
    }

    // 2. Per-method / per-associated-item #anchor chunks.
    let sections = extract_member_sections(&sanitized);
    for section in sections {
        let qualified_member = if item.qualified_symbol.is_empty() {
            section.name.clone()
        } else {
            format!("{}::{}", item.qualified_symbol, section.name)
        };
        let mut parts = vec![qualified_member.clone()];
        if let Some(sig) = section.signature
            && !sig.is_empty()
        {
            parts.push(sig);
        }
        if let Some(doc) = section.docblock
            && !doc.is_empty()
        {
            parts.push(doc);
        }

        chunks.push(IngestedChunk {
            url: url.clone(),
            anchor: section.anchor,
            title: qualified_member,
            breadcrumb: item.qualified_symbol.clone(),
            doc_type: section.doc_type,
            updated_epoch_days,
            scope_tag: scope_tag.to_owned(),
            body_text: truncate_chars(&parts.join("\n"), max_body_chars),
        });
    }

    chunks
}

struct MemberSection {
    anchor: String,
    doc_type: String,
    name: String,
    signature: Option<String>,
    docblock: Option<String>,
}

const MEMBER_ID_PREFIXES: &[&str] = &[
    "method.",
    "tymethod.",
    "associatedtype.",
    "associatedconstant.",
];

fn find_first_member_section_offset(html: &str) -> Option<usize> {
    let mut best: Option<usize> = None;
    for prefix in MEMBER_ID_PREFIXES {
        let needle_double = format!("id=\"{prefix}");
        let needle_single = format!("id='{prefix}");
        for needle in [&needle_double, &needle_single] {
            if let Some(pos) = html.find(needle.as_str()) {
                // Back up to the opening '<' of the element containing this id.
                let start = html[..pos].rfind('<').unwrap_or(pos);
                best = Some(best.map_or(start, |b| b.min(start)));
            }
        }
    }
    best
}

fn extract_member_sections(html: &str) -> Vec<MemberSection> {
    let mut hits: Vec<(usize, String, String, String)> = Vec::new();
    let mut cursor = 0usize;

    while cursor < html.len() {
        let rest = &html[cursor..];
        let Some(rel_id) = rest.find("id=\"") else {
            break;
        };
        let id_pos = cursor + rel_id;
        let val_start = id_pos + 4;
        let Some(rel_end) = html[val_start..].find('"') else {
            break;
        };
        let val_end = val_start + rel_end;
        let id_val = &html[val_start..val_end];

        if let Some(prefix) = MEMBER_ID_PREFIXES
            .iter()
            .copied()
            .find(|p| id_val.starts_with(p))
        {
            let name = &id_val[prefix.len()..];
            if !name.is_empty() && !name.contains(' ') {
                let tag_start = html[..id_pos].rfind('<').unwrap_or(id_pos);
                let doc_type = prefix.trim_end_matches('.').to_owned();
                hits.push((tag_start, id_val.to_owned(), doc_type, name.to_owned()));
            }
        }
        cursor = val_end + 1;
    }

    let mut out = Vec::with_capacity(hits.len());
    for (idx, (start, anchor, doc_type, name)) in hits.iter().enumerate() {
        let end = hits
            .get(idx + 1)
            .map_or(html.len(), |(next_start, ..)| *next_start);
        let slice = &html[*start..end];
        let signature = extract_method_signature(slice);
        let docblock = extract_first_docblock(slice);
        out.push(MemberSection {
            anchor: anchor.clone(),
            doc_type: doc_type.clone(),
            name: name.clone(),
            signature,
            docblock,
        });
    }
    out
}

fn extract_item_decl(html: &str) -> Option<String> {
    if let Some(inner) = extract_element_by_class(html, "item-decl") {
        let text = html_to_plain_text(inner);
        if !text.is_empty() {
            return Some(text);
        }
    }
    if let Some(inner) = extract_element_by_class(html, "rust") {
        let text = html_to_plain_text(inner);
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

fn extract_method_signature(html: &str) -> Option<String> {
    if let Some(inner) = extract_element_by_class(html, "code-header") {
        let text = html_to_plain_text(inner);
        if !text.is_empty() {
            return Some(text);
        }
    }
    if let Some(inner) = extract_element_by_class(html, "rust") {
        let text = html_to_plain_text(inner);
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

fn extract_first_docblock(html: &str) -> Option<String> {
    let inner = extract_element_by_class(html, "docblock")?;
    let text = html_to_plain_text(inner);
    if text.is_empty() { None } else { Some(text) }
}

/// Finds the first element whose `class="..."` contains `class_name` as a whole token
/// and returns its balanced inner HTML slice.
fn extract_element_by_class<'a>(html: &'a str, class_name: &str) -> Option<&'a str> {
    let mut cursor = 0usize;
    while cursor < html.len() {
        let rel_class = html[cursor..].find("class=\"")?;
        let class_pos = cursor + rel_class;
        let val_start = class_pos + 7;
        let val_end = val_start + html[val_start..].find('"')?;
        let class_val = &html[val_start..val_end];

        if class_val.split_whitespace().any(|t| t == class_name) {
            let tag_open = html[..class_pos].rfind('<')?;
            let tag_name_end = html[tag_open + 1..]
                .find(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/')
                .map(|o| tag_open + 1 + o)?;
            let tag_name = &html[tag_open + 1..tag_name_end];
            let open_tag_end = tag_open + html[tag_open..].find('>')? + 1;
            let content_start = open_tag_end;
            let content_end =
                find_matching_close_tag(html, content_start, tag_name).unwrap_or(html.len());
            return Some(&html[content_start..content_end]);
        }
        cursor = val_end + 1;
    }
    None
}

fn find_matching_close_tag(html: &str, start: usize, tag_name: &str) -> Option<usize> {
    let open_pat = format!("<{tag_name}");
    let close_pat = format!("</{tag_name}");
    let mut depth = 1usize;
    let mut cursor = start;

    while cursor < html.len() {
        let next_open = html[cursor..].find(&open_pat).map(|o| cursor + o);
        let next_close = html[cursor..].find(&close_pat).map(|o| cursor + o);

        match (next_open, next_close) {
            (Some(o), Some(c)) if o < c => {
                let after = o + open_pat.len();
                let is_boundary = html[after..]
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_whitespace() || ch == '>' || ch == '/');
                if is_boundary {
                    depth += 1;
                }
                cursor = after;
            }
            (_, Some(c)) => {
                let after = c + close_pat.len();
                let is_boundary = html[after..]
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_whitespace() || ch == '>');
                if is_boundary {
                    depth -= 1;
                    if depth == 0 {
                        return Some(c);
                    }
                }
                cursor = after;
            }
            _ => return None,
        }
    }
    None
}

/// Strips `<script>`, `<style>`, `<nav>`, and `<sidebar>` elements (including inner content).
fn strip_noise_elements(html: &str) -> String {
    let mut current = html.to_owned();
    for tag in ["script", "style", "nav", "sidebar"] {
        current = strip_tag_and_contents(&current, tag);
    }
    current
}

fn strip_tag_and_contents(html: &str, tag: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let mut out = String::with_capacity(html.len());
    let mut cursor = 0usize;

    while cursor < lower.len() {
        let Some(rel_open) = lower[cursor..].find(&open_pat) else {
            out.push_str(&html[cursor..]);
            break;
        };
        let open_idx = cursor + rel_open;
        let after_open = open_idx + open_pat.len();
        let is_exact_tag = lower[after_open..]
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_whitespace() || ch == '>' || ch == '/');
        if !is_exact_tag {
            out.push_str(&html[cursor..after_open]);
            cursor = after_open;
            continue;
        }
        out.push_str(&html[cursor..open_idx]);
        if let Some(rel_close) = lower[after_open..].find(&close_pat) {
            cursor = after_open + rel_close + close_pat.len();
        } else {
            // Unclosed noise tag: drop through end of document.
            break;
        }
    }
    out
}

/// Strips HTML tags, decodes common entities, and collapses whitespace into clean text.
pub fn html_to_plain_text(html: &str) -> String {
    let mut buf = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut tag_buf = String::new();

    for ch in html.chars() {
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let tag_lower = tag_buf.trim().to_ascii_lowercase();
                let name = tag_lower
                    .trim_start_matches('/')
                    .split_whitespace()
                    .next()
                    .unwrap_or("");
                if matches!(
                    name,
                    "br" | "p"
                        | "div"
                        | "li"
                        | "pre"
                        | "tr"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                ) {
                    buf.push(' ');
                }
                tag_buf.clear();
            } else {
                tag_buf.push(ch);
            }
        } else if ch == '<' {
            in_tag = true;
            tag_buf.clear();
        } else {
            buf.push(ch);
        }
    }

    let decoded = decode_html_entities(&buf);
    collapse_whitespace(&decoded)
}

fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;

    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let after_amp = &rest[amp_idx + 1..];
        let Some(semi_idx) = after_amp.find(';') else {
            out.push('&');
            rest = after_amp;
            continue;
        };
        if semi_idx > 12 {
            out.push('&');
            rest = after_amp;
            continue;
        }
        let entity = &after_amp[..semi_idx];
        match entity {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "quot" => out.push('"'),
            "#39" | "apos" => out.push('\''),
            "nbsp" => out.push(' '),
            other => {
                if let Some(hex) = other
                    .strip_prefix("#x")
                    .or_else(|| other.strip_prefix("#X"))
                    && let Ok(code) = u32::from_str_radix(hex, 16)
                    && let Some(c) = char::from_u32(code)
                {
                    out.push(c);
                } else if let Some(dec) = other.strip_prefix('#')
                    && let Ok(code) = dec.parse::<u32>()
                    && let Some(c) = char::from_u32(code)
                {
                    out.push(c);
                } else {
                    out.push('&');
                    out.push_str(other);
                    out.push(';');
                }
            }
        }
        rest = &after_amp[semi_idx + 1..];
    }
    out.push_str(rest);
    out
}

fn collapse_whitespace(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    let mut end_byte = input.len();
    for (idx, (byte_pos, _)) in input.char_indices().enumerate() {
        if idx == max_chars {
            end_byte = byte_pos;
            break;
        }
    }
    input[..end_byte].trim_end().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "seark_rustdoc_ingest_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn parses_rustdoc_item_paths_and_doc_types() {
        let p = parse_rustdoc_item_path("vec/struct.Vec.html", "std").unwrap();
        assert_eq!(p.doc_type, "struct");
        assert_eq!(p.qualified_symbol, "std::vec::Vec");
        assert_eq!(p.breadcrumb, "std::vec");

        let p2 = parse_rustdoc_item_path("std/option/enum.Option.html", "std").unwrap();
        assert_eq!(p2.doc_type, "enum");
        assert_eq!(p2.qualified_symbol, "std::option::Option");
        assert_eq!(p2.breadcrumb, "std::option");

        let p3 = parse_rustdoc_item_path("iter/trait.Iterator.html", "std").unwrap();
        assert_eq!(p3.doc_type, "trait");
        assert_eq!(p3.qualified_symbol, "std::iter::Iterator");

        let p4 = parse_rustdoc_item_path("mem/fn.drop.html", "std").unwrap();
        assert_eq!(p4.doc_type, "fn");
        assert_eq!(p4.qualified_symbol, "std::mem::drop");

        let p5 = parse_rustdoc_item_path("macro.println.html", "std").unwrap();
        assert_eq!(p5.doc_type, "macro");
        assert_eq!(p5.qualified_symbol, "std::println");

        let p6 = parse_rustdoc_item_path("primitive.slice.html", "std").unwrap();
        assert_eq!(p6.doc_type, "primitive");
        assert_eq!(p6.qualified_symbol, "std::slice");

        let p7 = parse_rustdoc_item_path("vec/index.html", "std").unwrap();
        assert_eq!(p7.doc_type, "mod");
        assert_eq!(p7.qualified_symbol, "std::vec");
        assert_eq!(p7.breadcrumb, "std::vec");
    }

    #[test]
    fn ingests_vec_html_and_skips_redirects_and_noise() {
        let root = temp_dir("vec");
        let std_dir = root.join("std");
        let vec_dir = std_dir.join("vec");
        let src_dir = std_dir.join("src");
        let static_dir = std_dir.join("static.files");
        fs::create_dir_all(&vec_dir).unwrap();
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&static_dir).unwrap();

        let vec_html = r#"<!DOCTYPE html>
<html>
<head>
<style>.hidden { display: none; }</style>
<script>console.log("ignore me");</script>
</head>
<body>
<nav class="sidebar"><div class="docblock">NAV NOISE</div></nav>
<main>
<pre class="rust item-decl">pub struct Vec&lt;T, A = Global&gt; { /* private fields */ }</pre>
<div class="docblock"><p>A contiguous growable array type with heap-allocated contents &amp; &quot;O(1)&quot; push.</p></div>
<section id="method.push" class="method">
<h4 class="code-header">pub fn push(&amp;mut self, value: T)</h4>
<div class="docblock"><p>Appends an element to the back of a collection&#39;s&nbsp;buffer.</p></div>
</section>
<section id="method.binary_search" class="method">
<h4 class="code-header">pub fn binary_search(&amp;self, x: &amp;T) -&gt; Result&lt;usize, usize&gt;</h4>
<div class="docblock"><p>Binary searches this slice for a given element.</p></div>
</section>
</main>
</body>
</html>"#;

        let redirect_html = r#"<!DOCTYPE html><html><head><meta http-equiv="refresh" content="0;URL=../../std/vec/struct.Vec.html"></head><body></body></html>"#;

        fs::write(vec_dir.join("struct.Vec.html"), vec_html).unwrap();
        fs::write(vec_dir.join("redirect.struct.Vec.html"), redirect_html).unwrap();
        fs::write(std_dir.join("all.html"), "<html><body>all</body></html>").unwrap();
        fs::write(
            std_dir.join("settings.html"),
            "<html><body>settings</body></html>",
        )
        .unwrap();
        fs::write(std_dir.join("help.html"), "<html><body>help</body></html>").unwrap();
        fs::write(
            src_dir.join("vec.rs.html"),
            "<html><body>source</body></html>",
        )
        .unwrap();
        fs::write(
            static_dir.join("rustdoc.html"),
            "<html><body>asset</body></html>",
        )
        .unwrap();

        let opts = RustdocIngestOptions {
            url_prefix: "https://doc.rust-lang.org/std/".to_owned(),
            root_crate: Some("std".to_owned()),
            scope_tag: "rust-std-1.88".to_owned(),
            updated_epoch_days: 20_400,
            max_files: None,
            max_chunks: None,
            max_body_chars: 1_200,
        };

        let chunks = ingest_rustdoc_html_dir(&std_dir, &opts).expect("ingest");
        assert_eq!(chunks.len(), 3);

        // Top-level summary chunk
        let top = &chunks[0];
        assert_eq!(top.url, "https://doc.rust-lang.org/std/vec/struct.Vec.html");
        assert_eq!(top.anchor, "");
        assert_eq!(top.title, "std::vec::Vec");
        assert_eq!(top.breadcrumb, "std::vec");
        assert_eq!(top.doc_type, "struct");
        assert_eq!(top.scope_tag, "rust-std-1.88");
        assert_eq!(top.updated_epoch_days, 20_400);
        assert!(top.body_text.contains("pub struct Vec<T, A = Global>"));
        assert!(top.body_text.contains("contiguous growable array type"));
        assert!(top.body_text.contains("& \"O(1)\""));
        assert!(!top.body_text.contains("NAV NOISE"));
        assert!(!top.body_text.contains("ignore me"));

        // Method chunk: push
        let push = &chunks[1];
        assert_eq!(
            push.url,
            "https://doc.rust-lang.org/std/vec/struct.Vec.html"
        );
        assert_eq!(push.anchor, "method.push");
        assert_eq!(push.title, "std::vec::Vec::push");
        assert_eq!(push.breadcrumb, "std::vec::Vec");
        assert_eq!(push.doc_type, "method");
        assert!(push.body_text.contains("std::vec::Vec::push"));
        assert!(push.body_text.contains("pub fn push(&mut self, value: T)"));
        assert!(
            push.body_text
                .contains("Appends an element to the back of a collection's buffer.")
        );

        // Method chunk: binary_search
        let bs = &chunks[2];
        assert_eq!(bs.anchor, "method.binary_search");
        assert_eq!(bs.title, "std::vec::Vec::binary_search");
        assert!(bs.body_text.contains("-> Result<usize, usize>"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn respects_max_chunks_cap() {
        let root = temp_dir("cap");
        let vec_dir = root.join("vec");
        fs::create_dir_all(&vec_dir).unwrap();
        let html = r#"<pre class="rust item-decl">pub struct Vec&lt;T&gt;</pre>
<div class="docblock">Vector.</div>
<section id="method.push"><h4 class="code-header">pub fn push(&amp;mut self, v: T)</h4><div class="docblock">Push.</div></section>
<section id="method.pop"><h4 class="code-header">pub fn pop(&amp;mut self) -&gt; Option&lt;T&gt;</h4><div class="docblock">Pop.</div></section>"#;
        fs::write(vec_dir.join("struct.Vec.html"), html).unwrap();

        let opts = RustdocIngestOptions {
            max_chunks: Some(2),
            ..Default::default()
        };
        let chunks = ingest_rustdoc_html_dir(&root, &opts).unwrap();
        assert_eq!(chunks.len(), 2);
        let _ = fs::remove_dir_all(&root);
    }
}
