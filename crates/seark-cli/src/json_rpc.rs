// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency JSON-RPC 2.0 protocol primitives re-exporting RFC 8259 JSON
//! types from `seark_core::json` (`#![forbid(unsafe_code)]`, `std`-only).

use std::collections::BTreeMap;

pub use seark_core::json::{JsonValue, parse_json};

pub const JSONRPC_PARSE_ERROR: i64 = -32_700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32_600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32_601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32_602;
pub const JSONRPC_INTERNAL_ERROR: i64 = -32_603;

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
