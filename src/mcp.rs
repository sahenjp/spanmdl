use crate::cli::{ingest_paths, IngestStats};
use crate::mdl::search;
use crate::model::{RecordInput, SpanEngine};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

fn result(id: Value, value: Value) -> String {
    json!({"jsonrpc":"2.0","id":id,"result":value}).to_string()
}

fn error(id: Value, code: i64, message: impl Into<String>) -> String {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message.into()}}).to_string()
}

fn tool_text(id: Value, value: Value) -> String {
    let text = serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".into());
    result(
        id,
        json!({
            "content":[{"type":"text","text":text}],
            "structuredContent":value,
            "isError":false
        }),
    )
}

fn tools_list() -> Value {
    json!({
        "tools":[
            {
                "name":"spanmdl_index_path",
                "description":"Recursively index UTF-8 text files or JSONL files",
                "inputSchema":{
                    "type":"object",
                    "properties":{"paths":{"type":"array","items":{"type":"string"}},"path":{"type":"string"}},
                    "required":[]
                }
            },
            {
                "name":"spanmdl_append",
                "description":"Append one raw UTF-8 record incrementally",
                "inputSchema":{
                    "type":"object",
                    "properties":{
                        "id":{"type":"string"},"source":{"type":"string"},"text":{"type":"string"},
                        "timestamp_epoch":{"type":["integer","null"]},"timestamp_label":{"type":["string","null"]},
                        "session_id":{"type":["string","null"]}
                    },
                    "required":["text"]
                }
            },
            {
                "name":"spanmdl_search",
                "description":"Counterfactual-MDL exact verbatim search",
                "inputSchema":{
                    "type":"object",
                    "properties":{"query":{"type":"string"},"budget":{"type":"integer","minimum":1}},
                    "required":["query"]
                }
            },
            {
                "name":"spanmdl_status",
                "description":"Index size and deterministic memory estimate",
                "inputSchema":{"type":"object","properties":{}}
            }
        ]
    })
}

fn paths_from_arguments(arguments: &Value) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = arguments.get("path").and_then(Value::as_str) {
        paths.push(PathBuf::from(path));
    }
    if let Some(array) = arguments.get("paths").and_then(Value::as_array) {
        paths.extend(array.iter().filter_map(Value::as_str).map(PathBuf::from));
    }
    paths
}

fn call_tool(engine: &mut SpanEngine, id: Value, params: &Value) -> String {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let empty = json!({});
    let arguments = params.get("arguments").unwrap_or(&empty);
    match name {
        "spanmdl_index_path" => {
            let paths = paths_from_arguments(arguments);
            if paths.is_empty() {
                return error(id, -32602, "spanmdl_index_path requires path or paths");
            }
            match ingest_paths(engine, &paths) {
                Ok(stats) => tool_text(
                    id,
                    serde_json::to_value(stats).unwrap_or_else(|_| json!({})),
                ),
                Err(message) => error(id, -32000, message),
            }
        }
        "spanmdl_append" => {
            let Some(text) = arguments.get("text").and_then(Value::as_str) else {
                return error(id, -32602, "spanmdl_append requires text");
            };
            let index = engine.records.len();
            let fallback_id = format!("mcp-{index}");
            let record_id = arguments
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or(&fallback_id);
            let timestamp_epoch = match arguments.get("timestamp_epoch") {
                None | Some(Value::Null) => None,
                Some(value) => {
                    let Some(timestamp) = value.as_i64() else {
                        return error(id, -32602, "timestamp_epoch must be a JSON integer");
                    };
                    Some(timestamp)
                }
            };
            engine.append_record(RecordInput {
                id: record_id.to_owned(),
                source: arguments
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or("mcp")
                    .to_owned(),
                timestamp_epoch,
                timestamp_label: arguments
                    .get("timestamp_label")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                session_id: arguments
                    .get("session_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                text: text.to_owned(),
            });
            tool_text(
                id,
                json!({"record_index":index,"records":engine.records.len()}),
            )
        }
        "spanmdl_search" => {
            let Some(query) = arguments.get("query").and_then(Value::as_str) else {
                return error(id, -32602, "spanmdl_search requires query");
            };
            let budget = match arguments.get("budget") {
                None | Some(Value::Null) => 2000usize,
                Some(value) => {
                    let Some(raw) = value.as_u64() else {
                        return error(id, -32602, "budget must be a positive JSON integer");
                    };
                    if raw == 0 {
                        return error(id, -32602, "budget must be at least 1");
                    }
                    let Ok(budget) = usize::try_from(raw) else {
                        return error(id, -32602, "budget is too large");
                    };
                    budget
                }
            };
            tool_text(
                id,
                serde_json::to_value(search(engine, query, budget)).unwrap_or_else(|_| json!({})),
            )
        }
        "spanmdl_status" => tool_text(
            id,
            json!({
                "records":engine.records.len(),
                "seed_postings":engine.seeds.posting_count(),
                "seed_keys":engine.seeds.key_count(),
                "context_entries":engine.model.entry_count(),
                "model_chars":engine.model.total_chars(),
                "memory_estimate_bytes":engine.memory_estimate_bytes(),
                "ingest":IngestStats{files:0,records:engine.records.len(),bytes:0,skipped:0},
            }),
        ),
        _ => error(id, -32601, format!("unknown tool {name}")),
    }
}

fn handle_message(engine: &mut SpanEngine, line: &str) -> Option<String> {
    let message = match serde_json::from_str::<Value>(line) {
        Ok(message) => message,
        Err(parse) => return Some(error(Value::Null, -32700, parse.to_string())),
    };
    if !message.is_object() {
        return Some(error(Value::Null, -32600, "request must be a JSON object"));
    }
    let notification = message.get("id").is_none();
    let id = message.get("id").cloned().unwrap_or(Value::Null);
    if message.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return (!notification).then(|| error(id, -32600, "jsonrpc must be exactly 2.0"));
    }
    let Some(method) = message.get("method").and_then(Value::as_str) else {
        return (!notification).then(|| error(id, -32600, "request requires a method string"));
    };
    let response = match method {
        "initialize" => Some(result(
            id,
            json!({
                "protocolVersion":"2024-11-05",
                "capabilities":{"tools":{"listChanged":false}},
                "serverInfo":{"name":"spanmdl","version":env!("CARGO_PKG_VERSION")}
            }),
        )),
        "notifications/initialized" | "initialized" => None,
        "tools/list" => Some(result(id, tools_list())),
        "tools/call" => {
            let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
            Some(call_tool(engine, id, &params))
        }
        "ping" => Some(result(id, json!({}))),
        _ if !notification => Some(error(id, -32601, format!("unknown method {method}"))),
        _ => None,
    };
    if notification {
        None
    } else {
        response
    }
}

pub fn run_mcp() -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    let mut engine = SpanEngine::new();
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = handle_message(&mut engine, &line) {
            writeln!(stdout, "{response}").map_err(|error| error.to_string())?;
            stdout.flush().map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error_code(response: &str) -> i64 {
        serde_json::from_str::<Value>(response).unwrap()["error"]["code"]
            .as_i64()
            .unwrap()
    }

    fn search_call(id: usize, budget: Value) -> String {
        json!({
            "jsonrpc":"2.0",
            "id":id,
            "method":"tools/call",
            "params":{"name":"spanmdl_search","arguments":{"query":"test","budget":budget}}
        })
        .to_string()
    }

    #[test]
    fn parse_error_gets_jsonrpc_error_response() {
        let mut engine = SpanEngine::new();
        let response = handle_message(&mut engine, "{not json").expect("parse error response");
        assert_eq!(error_code(&response), -32700);
    }

    #[test]
    fn notification_produces_no_response() {
        let mut engine = SpanEngine::new();
        assert!(handle_message(&mut engine, r#"{"jsonrpc":"2.0","method":"ping"}"#).is_none());
        assert!(handle_message(
            &mut engine,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
        )
        .is_none());
    }

    #[test]
    fn non_jsonrpc_2_request_is_invalid() {
        let mut engine = SpanEngine::new();
        for version in [json!("1.0"), json!(2.0), Value::Null] {
            let request = json!({"jsonrpc":version,"id":1,"method":"ping"}).to_string();
            let response = handle_message(&mut engine, &request).expect("invalid request response");
            assert_eq!(error_code(&response), -32600);
        }
    }

    #[test]
    fn search_budget_must_be_positive_integer() {
        let mut engine = SpanEngine::new();
        for budget in [json!(0), json!("500"), json!(-1), json!(1.5)] {
            let response = handle_message(&mut engine, &search_call(9, budget))
                .expect("invalid params response");
            assert_eq!(error_code(&response), -32602);
        }
        let response =
            handle_message(&mut engine, &search_call(9, json!(1))).expect("valid search response");
        assert!(serde_json::from_str::<Value>(&response)
            .unwrap()
            .get("result")
            .is_some());
    }

    #[test]
    fn append_timestamp_must_be_integer_when_present() {
        let mut engine = SpanEngine::new();
        for timestamp in [json!("123"), json!(1.5)] {
            let request = json!({
                "jsonrpc":"2.0",
                "id":2,
                "method":"tools/call",
                "params":{"name":"spanmdl_append","arguments":{"text":"hello","timestamp_epoch":timestamp}}
            })
            .to_string();
            let response = handle_message(&mut engine, &request).expect("invalid params response");
            assert_eq!(error_code(&response), -32602);
        }
        let request = json!({
            "jsonrpc":"2.0",
            "id":2,
            "method":"tools/call",
            "params":{"name":"spanmdl_append","arguments":{"text":"hello","timestamp_epoch":123}}
        })
        .to_string();
        let response = handle_message(&mut engine, &request).expect("valid append response");
        assert!(serde_json::from_str::<Value>(&response)
            .unwrap()
            .get("result")
            .is_some());
    }
}
