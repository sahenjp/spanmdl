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
            engine.append_record(RecordInput {
                id: record_id.to_owned(),
                source: arguments
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or("mcp")
                    .to_owned(),
                timestamp_epoch: arguments.get("timestamp_epoch").and_then(Value::as_i64),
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
            let budget = arguments
                .get("budget")
                .and_then(Value::as_u64)
                .unwrap_or(2000) as usize;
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

pub fn run_mcp() -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    let mut engine = SpanEngine::new();
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let message = match serde_json::from_str::<Value>(&line) {
            Ok(message) => message,
            Err(parse) => {
                writeln!(stdout, "{}", error(Value::Null, -32700, parse.to_string()))
                    .map_err(|e| e.to_string())?;
                continue;
            }
        };
        let method = message.get("method").and_then(Value::as_str).unwrap_or("");
        let id = message.get("id").cloned().unwrap_or(Value::Null);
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
                Some(call_tool(&mut engine, id, &params))
            }
            "ping" => Some(result(id, json!({}))),
            _ if message.get("id").is_some() => {
                Some(error(id, -32601, format!("unknown method {method}")))
            }
            _ => None,
        };
        if let Some(response) = response {
            writeln!(stdout, "{response}").map_err(|error| error.to_string())?;
            stdout.flush().map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}
