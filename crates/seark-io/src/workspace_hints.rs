// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in workspace and lockfile hint resolver (`--workspace-hints`, Section 4.3).
//!
//! Never runs implicitly. When explicitly invoked by the user, inspects an
//! optional `.seark.toml` and top-level lockfiles (`Cargo.lock`,
//! `package-lock.json`, `uv.lock`, `flake.lock`) in read-only mode using only
//! the Rust standard library.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::Path;

/// Hints extracted from `.seark.toml` and top-level workspace lockfiles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceHints {
    /// Pack names explicitly requested in `.seark.toml` or inferred from lockfiles.
    pub suggested_packs: Vec<String>,
    /// Optional preferred version/scope string from `.seark.toml` (or inferred major-minor).
    pub preferred_scope: Option<String>,
    /// Detected `(package_name, version_hint)` pairs extracted from lockfiles.
    pub detected_packages: Vec<(String, String)>,
}

/// Resolves opt-in workspace hints from `workspace_dir`.
///
/// Missing `.seark.toml` or lockfiles are silently ignored; an empty directory
/// returns `Ok(WorkspaceHints::default())`.
pub fn resolve_workspace_hints(workspace_dir: &Path) -> io::Result<WorkspaceHints> {
    let mut hints = WorkspaceHints::default();
    if !workspace_dir.is_dir() {
        return Ok(hints);
    }

    let mut seen_packs: BTreeSet<String> = BTreeSet::new();
    let mut seen_pkgs: BTreeSet<(String, String)> = BTreeSet::new();

    // 1. Optional .seark.toml
    let seark_toml = workspace_dir.join(".seark.toml");
    if seark_toml.is_file() {
        let content = fs::read_to_string(&seark_toml)?;
        let (packs, preferred_scope) = parse_seark_toml(&content);
        for pack in packs {
            if seen_packs.insert(pack.clone()) {
                hints.suggested_packs.push(pack);
            }
        }
        if preferred_scope.is_some() {
            hints.preferred_scope = preferred_scope;
        }
    }

    // 2. Cargo.lock
    let cargo_lock = workspace_dir.join("Cargo.lock");
    if cargo_lock.is_file() {
        let content = fs::read_to_string(&cargo_lock)?;
        let pkgs = parse_toml_package_lock(&content);
        if !pkgs.is_empty() && seen_packs.insert("rust-std".to_owned()) {
            hints.suggested_packs.push("rust-std".to_owned());
        }
        for entry in pkgs {
            if seen_pkgs.insert(entry.clone()) {
                hints.detected_packages.push(entry);
            }
        }
    }

    // 3. uv.lock (TOML [[package]] layout)
    let uv_lock = workspace_dir.join("uv.lock");
    if uv_lock.is_file() {
        let content = fs::read_to_string(&uv_lock)?;
        let pkgs = parse_toml_package_lock(&content);
        if !pkgs.is_empty() && seen_packs.insert("python-stdlib".to_owned()) {
            hints.suggested_packs.push("python-stdlib".to_owned());
        }
        for entry in pkgs {
            if seen_pkgs.insert(entry.clone()) {
                hints.detected_packages.push(entry);
            }
        }
    }

    // 4. package-lock.json
    let npm_lock = workspace_dir.join("package-lock.json");
    if npm_lock.is_file() {
        let content = fs::read_to_string(&npm_lock)?;
        let pkgs = parse_package_lock_json(&content);
        if !pkgs.is_empty() && seen_packs.insert("node-stdlib".to_owned()) {
            hints.suggested_packs.push("node-stdlib".to_owned());
        }
        for entry in pkgs {
            if seen_pkgs.insert(entry.clone()) {
                hints.detected_packages.push(entry);
            }
        }
    }

    // 5. flake.lock
    let flake_lock = workspace_dir.join("flake.lock");
    if flake_lock.is_file() {
        let content = fs::read_to_string(&flake_lock)?;
        let pkgs = parse_flake_lock(&content);
        if !pkgs.is_empty() && seen_packs.insert("nixpkgs".to_owned()) {
            hints.suggested_packs.push("nixpkgs".to_owned());
        }
        for entry in pkgs {
            if seen_pkgs.insert(entry.clone()) {
                hints.detected_packages.push(entry);
            }
        }
    }

    Ok(hints)
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_double && !in_single => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote_toml_string(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        Some(trimmed[1..trimmed.len() - 1].to_owned())
    } else {
        None
    }
}

fn parse_seark_toml(content: &str) -> (Vec<String>, Option<String>) {
    let mut packs = Vec::new();
    let mut preferred_scope = None;
    let mut in_packs_array = false;
    let mut array_buf = String::new();

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if in_packs_array {
            array_buf.push(' ');
            array_buf.push_str(line);
            if line.contains(']') {
                in_packs_array = false;
                packs.extend(parse_toml_string_array(&array_buf));
                array_buf.clear();
            }
            continue;
        }

        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();

        match key {
            "packs" => {
                if val.starts_with('[') && val.contains(']') {
                    packs.extend(parse_toml_string_array(val));
                } else if val.starts_with('[') {
                    in_packs_array = true;
                    array_buf.push_str(val);
                }
            }
            "preferred_scope" => {
                if let Some(s) = unquote_toml_string(val)
                    && !s.is_empty()
                {
                    preferred_scope = Some(s);
                }
            }
            _ => {}
        }
    }

    (packs, preferred_scope)
}

fn parse_toml_string_array(raw: &str) -> Vec<String> {
    let start = raw.find('[').map_or(0, |i| i + 1);
    let end = raw.rfind(']').unwrap_or(raw.len());
    raw[start..end]
        .split(',')
        .filter_map(unquote_toml_string)
        .filter(|s| !s.is_empty())
        .collect()
}

/// Parses `[[package]]` entries from `Cargo.lock` or `uv.lock`.
fn parse_toml_package_lock(content: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut in_pkg = false;
    let mut cur_name: Option<String> = None;
    let mut cur_version: Option<String> = None;

    let flush = |name: &mut Option<String>,
                 version: &mut Option<String>,
                 out: &mut Vec<(String, String)>| {
        if let (Some(n), Some(v)) = (name.take(), version.take()) {
            let hint = version_major_minor(&v);
            out.push((n, hint));
        } else {
            name.take();
            version.take();
        }
    };

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[package]]" {
            if in_pkg {
                flush(&mut cur_name, &mut cur_version, &mut out);
            }
            in_pkg = true;
            continue;
        }
        if line.starts_with('[') {
            if in_pkg {
                flush(&mut cur_name, &mut cur_version, &mut out);
                in_pkg = false;
            }
            continue;
        }
        if !in_pkg {
            continue;
        }
        if let Some((key, val)) = line.split_once('=') {
            match key.trim() {
                "name" => cur_name = unquote_toml_string(val),
                "version" => cur_version = unquote_toml_string(val),
                _ => {}
            }
        }
    }
    if in_pkg {
        flush(&mut cur_name, &mut cur_version, &mut out);
    }

    out
}

/// Lightweight parser for `package-lock.json` dependencies / `node_modules/` entries.
fn parse_package_lock_json(content: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut current_pkg: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("\"node_modules/")
            && let Some(end_q) = rest.find('"')
        {
            let pkg = &rest[..end_q];
            if !pkg.is_empty() {
                current_pkg = Some(pkg.to_owned());
            }
            continue;
        }
        if let Some(pkg) = current_pkg.clone()
            && let Some(ver) = extract_json_string_field(line, "version")
        {
            out.push((pkg, version_major_minor(&ver)));
            current_pkg = None;
            continue;
        }
        if line == "}" || line == "}," {
            current_pkg = None;
        }
    }

    out
}

/// Lightweight parser for Nix `flake.lock` top-level input nodes.
fn parse_flake_lock(content: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut in_nodes = false;
    let mut depth: usize = 0;
    let mut nodes_depth: usize = 0;
    let mut current_node: Option<String> = None;
    let mut node_ref: Option<String> = None;
    let mut node_rev: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        let opens = line.chars().filter(|&c| c == '{').count();
        let closes = line.chars().filter(|&c| c == '}').count();

        if !in_nodes && line.starts_with("\"nodes\"") && line.contains('{') {
            in_nodes = true;
            depth += opens;
            depth = depth.saturating_sub(closes);
            nodes_depth = depth;
            continue;
        }

        if in_nodes {
            if depth == nodes_depth
                && line.ends_with('{')
                && let Some(key) = extract_leading_json_key(line)
                && key != "root"
            {
                current_node = Some(key);
                node_ref = None;
                node_rev = None;
            } else if current_node.is_some() {
                if let Some(r) = extract_json_string_field(line, "ref") {
                    node_ref = Some(r);
                } else if let Some(rev) = extract_json_string_field(line, "rev") {
                    let short: String = rev.chars().take(7).collect();
                    node_rev = Some(short);
                }
            }

            depth += opens;
            depth = depth.saturating_sub(closes);

            if depth == nodes_depth
                && closes > 0
                && let Some(name) = current_node.take()
            {
                let version_hint = node_ref
                    .take()
                    .or_else(|| node_rev.take())
                    .unwrap_or_else(|| "locked".to_owned());
                out.push((name, version_hint));
            } else if depth < nodes_depth {
                in_nodes = false;
            }
        } else {
            depth += opens;
            depth = depth.saturating_sub(closes);
        }
    }

    out
}

fn extract_leading_json_key(line: &str) -> Option<String> {
    let rest = line.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn extract_json_string_field(line: &str, field: &str) -> Option<String> {
    let prefix = format!("\"{field}\"");
    let rest = line.strip_prefix(&prefix)?;
    let after_colon = rest.trim_start().strip_prefix(':')?.trim_start();
    let val_rest = after_colon.strip_prefix('"')?;
    let end = val_rest.find('"')?;
    Some(val_rest[..end].to_owned())
}

/// Converts `"1.88.2"` -> `"1.88"`, `"2.0.0-alpha"` -> `"2.0"`, `"3"` -> `"3"`.
fn version_major_minor(version: &str) -> String {
    let core = version.split(['-', '+']).next().unwrap_or(version).trim();
    let mut parts = core.split('.');
    match (parts.next(), parts.next()) {
        (Some(maj), Some(min)) if !maj.is_empty() && !min.is_empty() => format!("{maj}.{min}"),
        (Some(maj), _) if !maj.is_empty() => maj.to_owned(),
        _ => version.to_owned(),
    }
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
            "seark_workspace_hints_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn empty_directory_returns_default_hints() {
        let dir = temp_dir("empty");
        let hints = resolve_workspace_hints(&dir).expect("resolve");
        assert_eq!(hints, WorkspaceHints::default());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_seark_toml_cargo_lock_and_flake_lock() {
        let dir = temp_dir("full");

        fs::write(
            dir.join(".seark.toml"),
            r#"
# project seark config
packs = ["rust-std", "tokio"]
preferred_scope = "rust-std-1.88"
"#,
        )
        .unwrap();

        fs::write(
            dir.join("Cargo.lock"),
            r#"version = 4

[[package]]
name = "serde"
version = "1.0.219"

[[package]]
name = "tokio"
version = "1.44.1"
"#,
        )
        .unwrap();

        fs::write(
            dir.join("flake.lock"),
            r#"{
  "nodes": {
    "nixpkgs": {
      "locked": {
        "lastModified": 1735689600,
        "rev": "abcdef1234567890",
        "type": "github"
      },
      "original": {
        "ref": "nixos-24.11",
        "type": "github"
      }
    },
    "root": {
      "inputs": {
        "nixpkgs": "nixpkgs"
      }
    }
  },
  "root": "root",
  "version": 7
}"#,
        )
        .unwrap();

        let hints = resolve_workspace_hints(&dir).expect("resolve");
        assert_eq!(hints.preferred_scope.as_deref(), Some("rust-std-1.88"));
        assert!(hints.suggested_packs.contains(&"rust-std".to_owned()));
        assert!(hints.suggested_packs.contains(&"tokio".to_owned()));
        assert!(hints.suggested_packs.contains(&"nixpkgs".to_owned()));
        assert!(
            hints
                .detected_packages
                .contains(&("serde".to_owned(), "1.0".to_owned()))
        );
        assert!(
            hints
                .detected_packages
                .contains(&("tokio".to_owned(), "1.44".to_owned()))
        );
        assert!(
            hints
                .detected_packages
                .contains(&("nixpkgs".to_owned(), "nixos-24.11".to_owned()))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_package_lock_json_and_uv_lock() {
        let dir = temp_dir("npm_uv");
        fs::write(
            dir.join("package-lock.json"),
            r#"{
  "packages": {
    "": { "name": "app" },
    "node_modules/react": {
      "version": "19.0.1"
    }
  }
}"#,
        )
        .unwrap();
        fs::write(
            dir.join("uv.lock"),
            r#"[[package]]
name = "pytest"
version = "8.3.4"
"#,
        )
        .unwrap();

        let hints = resolve_workspace_hints(&dir).expect("resolve");
        assert!(hints.suggested_packs.contains(&"node-stdlib".to_owned()));
        assert!(hints.suggested_packs.contains(&"python-stdlib".to_owned()));
        assert!(
            hints
                .detected_packages
                .contains(&("react".to_owned(), "19.0".to_owned()))
        );
        assert!(
            hints
                .detected_packages
                .contains(&("pytest".to_owned(), "8.3".to_owned()))
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
