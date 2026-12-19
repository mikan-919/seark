// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency RFC 8259 JSON parser/serializer and JSON-RPC 2.0 protocol
//! primitives (`#![forbid(unsafe_code)]`, `std`-only).

use std::collections::BTreeMap;
use std::fmt;

/// Maximum nested array/object depth permitted when parsing untrusted JSON.
pub const MAX_JSON_DEPTH: usize = 64;

pub const JSONRPC_PARSE_ERROR: i64 = -32_700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32_600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32_601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32_602;
pub const JSONRPC_INTERNAL_ERROR: i64 = -32_603;

/// RFC 8259 JSON value tree with deterministic `BTreeMap` object key ordering.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    #[must_use]
    pub fn obj(entries: impl IntoIterator<Item = (&'static str, JsonValue)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(k.to_owned(), v);
        }
        Self::Object(map)
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(u) => Some(*u),
            Self::Int(i) => u64::try_from(*i).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|u| usize::try_from(u).ok())
    }

    #[must_use]
    pub const fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|m| m.get(key))
    }

    /// Serializes `self` as compact single-line UTF-8 JSON (safe for newline-delimited MCP stdio).
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out);
        out
    }

    fn write_into(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => out.push_str(&i.to_string()),
            Self::Uint(u) => out.push_str(&u.to_string()),
            Self::Float(fl) => {
                if fl.is_finite() {
                    let s = fl.to_string();
                    out.push_str(&s);
                } else {
                    out.push_str("null");
                }
            }
            Self::Str(s) => write_escaped_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_into(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_into(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(HEX[((code >> 4) & 0x0f) as usize] as char);
                out.push(HEX[(code & 0x0f) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// JSON syntax error with byte offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonParseError {
    pub offset: usize,
    pub message: &'static str,
}

impl fmt::Display for JsonParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "JSON parse error at byte {}: {}",
            self.offset, self.message
        )
    }
}

impl std::error::Error for JsonParseError {}

struct Parser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

/// Parses an RFC 8259 UTF-8 JSON text into a [`JsonValue`].
pub fn parse_json(input: &str) -> Result<JsonValue, JsonParseError> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        src: input,
        pos: 0,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(p.err("trailing characters after JSON value"));
    }
    Ok(val)
}

impl<'a> Parser<'a> {
    fn err(&self, message: &'static str) -> JsonParseError {
        JsonParseError {
            offset: self.pos,
            message,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonParseError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("exceeded maximum JSON nesting depth"));
        }
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.err("unexpected end of JSON input"));
        };
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err("unexpected token")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonParseError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonParseError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected '\"'"));
        }
        self.pos += 1;
        let mut out = String::new();

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(self.err("unterminated escape sequence"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            // Expect UTF-16 low surrogate `\uDC00..\uDFFF`.
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(self.err("unpaired UTF-16 high surrogate"));
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(self.err("invalid UTF-16 low surrogate"));
                            }
                            let cp = 0x10000
                                + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err("invalid Unicode scalar"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err(self.err("unpaired UTF-16 low surrogate"));
                        } else {
                            let ch = char::from_u32(u32::from(u1))
                                .ok_or_else(|| self.err("invalid Unicode scalar"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid string escape")),
                }
            } else {
                let tail = &self.src[self.pos..];
                let ch = tail
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("invalid UTF-8"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonParseError> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(self.err("truncated \\uXXXX escape"));
        };
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(self.err("non-hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonParseError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonParseError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("leading zero in JSON number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = &self.src[start..self.pos];
        if !is_float {
            if let Ok(i) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
            if let Ok(u) = slice.parse::<u64>() {
                return Ok(JsonValue::Uint(u));
            }
        }
        let fl = slice
            .parse::<f64>()
            .map_err(|_| self.err("invalid floating-point literal"))?;
        if !fl.is_finite() {
            return Err(self.err("JSON number overflowed finite f64"));
        }
        Ok(JsonValue::Float(fl))
    }
}

// ============================================================================
// JSON-RPC 2.0 Request / Notification / Response Types
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsonRpcId {
    Null,
    Int(i64),
    Str(String),
}

impl JsonRpcId {
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        match self {
            Self::Null => JsonValue::Null,
            Self::Int(i) => JsonValue::Int(*i),
            Self::Str(s) => JsonValue::Str(s.clone()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct JsonRpcRequest {
    /// `None` indicates a JSON-RPC 2.0 Notification (no response must be sent).
    pub id: Option<JsonRpcId>,
    pub method: String,
    pub params: JsonValue,
}

/// Validates and extracts a JSON-RPC 2.0 request or notification from a parsed [`JsonValue`].
pub fn decode_jsonrpc_request(
    val: &JsonValue,
) -> Result<JsonRpcRequest, (Option<JsonRpcId>, String)> {
    let Some(obj) = val.as_object() else {
        return Err((None, "JSON-RPC payload must be an object".to_owned()));
    };

    let parsed_id = if let Some(id_val) = obj.get("id") {
        let id = match id_val {
            JsonValue::Null => JsonRpcId::Null,
            JsonValue::Int(i) => JsonRpcId::Int(*i),
            JsonValue::Uint(u) => i64::try_from(*u).map(JsonRpcId::Int).map_err(|_| {
                (
                    Some(JsonRpcId::Null),
                    "JSON-RPC integer id overflow".to_owned(),
                )
            })?,
            JsonValue::Str(s) => JsonRpcId::Str(s.clone()),
            _ => {
                return Err((
                    Some(JsonRpcId::Null),
                    "JSON-RPC id must be string, integer, or null".to_owned(),
                ));
            }
        };
        Some(id)
    } else {
        None
    };

    match obj.get("jsonrpc").and_then(JsonValue::as_str) {
        Some("2.0") => {}
        _ => {
            return Err((
                parsed_id,
                "missing or unsupported jsonrpc version (expected \"2.0\")".to_owned(),
            ));
        }
    }

    let Some(method) = obj.get("method").and_then(JsonValue::as_str) else {
        return Err((parsed_id, "missing string 'method' field".to_owned()));
    };
    let params = obj.get("params").cloned().unwrap_or(JsonValue::Null);

    Ok(JsonRpcRequest {
        id: parsed_id,
        method: method.to_owned(),
        params,
    })
}

#[must_use]
pub fn jsonrpc_ok(id: &JsonRpcId, result: JsonValue) -> JsonValue {
    JsonValue::obj([
        ("jsonrpc", JsonValue::Str("2.0".to_owned())),
        ("id", id.to_json()),
        ("result", result),
    ])
}

#[must_use]
pub fn jsonrpc_err(id: &JsonRpcId, code: i64, message: &str, data: Option<JsonValue>) -> JsonValue {
    let mut err_map = BTreeMap::new();
    err_map.insert("code".to_owned(), JsonValue::Int(code));
    err_map.insert("message".to_owned(), JsonValue::Str(message.to_owned()));
    if let Some(d) = data {
        err_map.insert("data".to_owned(), d);
    }
    JsonValue::obj([
        ("jsonrpc", JsonValue::Str("2.0".to_owned())),
        ("id", id.to_json()),
        ("error", JsonValue::Object(err_map)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_surrogates_and_depth_limit() {
        let raw =
            r#"{"msg":"Rocket \uD83D\uDE80 \n\"ok\"","nums":[0,-42,3.5],"flag":true,"nil":null}"#;
        let parsed = parse_json(raw).expect("parse valid json");
        assert_eq!(
            parsed.get("msg").and_then(JsonValue::as_str),
            Some("Rocket 🚀 \n\"ok\"")
        );
        let serialized = parsed.to_json_string();
        let reparsed = parse_json(&serialized).expect("reparse");
        assert_eq!(parsed, reparsed);

        // Exceeding MAX_JSON_DEPTH must return an error without overflowing stack.
        let deep = format!("{}{}{}", "[".repeat(70), "1", "]".repeat(70));
        assert!(parse_json(&deep).is_err());

        // Leading zero and trailing comma must fail.
        assert!(parse_json("01").is_err());
        assert!(parse_json("[1,]").is_err());
    }
}
