use crate::mdl::search;
use crate::model::{RecordInput, SpanEngine};
use crate::store::IndexStore;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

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
                "description":"Rendered evidence and verdict only. Budget includes headers and uses estimate_tokens, a model-independent estimate.",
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

/// JSON-RPC 2.0 server state. The store is authoritative: it is loaded from the
/// optional `--index` file and its WAL on startup, kept in step with every
/// successful `spanmdl_index_path`/`spanmdl_append`, compacted atomically after
/// indexing, and appended to the WAL after incremental memory writes.
pub struct McpServer {
    engine: SpanEngine,
    store: IndexStore,
    index_path: Option<PathBuf>,
}

impl McpServer {
    pub fn new(index_path: Option<PathBuf>) -> Result<Self, String> {
        let store = match index_path.as_deref() {
            Some(path) => IndexStore::load_or_new(path)?,
            None => IndexStore::default(),
        };
        let engine = store.build_engine();
        Ok(Self {
            engine,
            store,
            index_path,
        })
    }

    pub fn index_path(&self) -> Option<&Path> {
        self.index_path.as_deref()
    }

    pub fn record_count(&self) -> usize {
        self.store.records.len()
    }

    fn persist(&self) -> Result<(), String> {
        match self.index_path.as_deref() {
            Some(path) => self.store.save(path),
            None => Ok(()),
        }
    }

    fn rebuild(&mut self) {
        self.engine = self.store.build_engine();
    }

    fn call_tool(&mut self, id: Value, params: &Value) -> String {
        let name = params.get("name").and_then(Value::as_str).unwrap_or("");
        let empty = json!({});
        let arguments = params.get("arguments").unwrap_or(&empty);
        match name {
            "spanmdl_index_path" => {
                let paths = paths_from_arguments(arguments);
                if paths.is_empty() {
                    return error(id, -32602, "spanmdl_index_path requires path or paths");
                }
                match self.store.sync_paths(&paths) {
                    Ok(stats) => {
                        self.rebuild();
                        if let Err(message) = self.persist() {
                            return error(id, -32000, message);
                        }
                        let bytes: usize = self
                            .store
                            .records
                            .iter()
                            .map(|record| record.text.len())
                            .sum();
                        tool_text(
                            id,
                            json!({
                                "files": stats.added + stats.updated + stats.unchanged,
                                "records": stats.total_records,
                                "bytes": bytes,
                                "added": stats.added,
                                "updated": stats.updated,
                                "removed": stats.removed,
                                "unchanged": stats.unchanged,
                                "elapsed_ms": stats.elapsed_ms,
                                "persisted": self.index_path.is_some(),
                            }),
                        )
                    }
                    Err(message) => error(id, -32000, message),
                }
            }
            "spanmdl_append" => {
                let Some(text) = arguments.get("text").and_then(Value::as_str) else {
                    return error(id, -32602, "spanmdl_append requires text");
                };
                let index = self.engine.records.len();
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
                let record = RecordInput {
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
                };
                if let Some(path) = self.index_path.as_deref() {
                    if let Err(message) = IndexStore::append_wal(path, &record) {
                        return error(id, -32000, message);
                    }
                }
                self.store.records.push(record.clone());
                self.engine.append_record(record);
                tool_text(
                    id,
                    json!({
                        "record_index":index,
                        "records":self.engine.records.len(),
                        "persisted":self.index_path.is_some(),
                    }),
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
                let output = search(&self.engine, query, budget);
                result(
                    id,
                    json!({"content":[{"type":"text","text":output.rendered}],"isError":false}),
                )
            }
            "spanmdl_status" => tool_text(
                id,
                json!({
                    "records":self.engine.records.len(),
                    "seed_postings":self.engine.seeds.posting_count(),
                    "seed_keys":self.engine.seeds.key_count(),
                    "context_entries":self.engine.model.entry_count(),
                    "model_chars":self.engine.model.total_chars(),
                    "memory_estimate_bytes":self.engine.memory_estimate_bytes(),
                    "tracked_files":self.store.manifest.len(),
                    "roots":self.store.roots,
                    "index_path":self.index_path.as_ref().map(|path| path.display().to_string()),
                }),
            ),
            _ => error(id, -32601, format!("unknown tool {name}")),
        }
    }

    pub fn handle_message(&mut self, line: &str) -> Option<String> {
        let message = match serde_json::from_str::<Value>(line) {
            Ok(message) => message,
            Err(parse) => return Some(error(Value::Null, -32700, parse.to_string())),
        };
        if !message.is_object() {
            return Some(error(Value::Null, -32600, "request must be a JSON object"));
        }
        let notification = message.get("id").is_none();
        let raw_id = message.get("id");
        let id = raw_id.cloned().unwrap_or(Value::Null);
        if raw_id.is_some_and(|value| !value.is_null() && !value.is_string() && !value.is_number())
        {
            return Some(error(
                Value::Null,
                -32600,
                "id must be a string, number, or null",
            ));
        }
        if message.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(error(id, -32600, "jsonrpc must be exactly 2.0"));
        }
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            return Some(error(id, -32600, "request requires a method string"));
        };
        if message
            .get("params")
            .is_some_and(|params| !params.is_null() && !params.is_object() && !params.is_array())
        {
            return Some(error(
                id,
                -32600,
                "params must be an object, array, or null when present",
            ));
        }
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
                Some(self.call_tool(id, &params))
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
}

pub fn run_mcp(index_path: Option<PathBuf>) -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    let mut server = McpServer::new(index_path)?;
    for line in stdin.lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = server.handle_message(&line) {
            writeln!(stdout, "{response}").map_err(|error| error.to_string())?;
            stdout.flush().map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn error_code(response: &str) -> i64 {
        serde_json::from_str::<Value>(response).unwrap()["error"]["code"]
            .as_i64()
            .unwrap()
    }

    fn search_call_query(id: usize, budget: Value, query: &str) -> String {
        json!({
            "jsonrpc":"2.0",
            "id":id,
            "method":"tools/call",
            "params":{"name":"spanmdl_search","arguments":{"query":query,"budget":budget}}
        })
        .to_string()
    }

    fn search_call(id: usize, budget: Value) -> String {
        search_call_query(id, budget, "test")
    }

    fn append_call(id: usize, text: &str) -> String {
        json!({
            "jsonrpc":"2.0",
            "id":id,
            "method":"tools/call",
            "params":{"name":"spanmdl_append","arguments":{
                "text":text,
                "id":"memory-1",
                "source":"memory/logs",
                "session_id":"s1"
            }}
        })
        .to_string()
    }

    fn structured(response: &str) -> Value {
        serde_json::from_str::<Value>(response).unwrap()["result"]["structuredContent"].clone()
    }

    fn temp_index(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("spanmdl-mcp-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("create temp dir");
        directory.join("index.spanmdl")
    }

    #[test]
    fn parse_error_gets_jsonrpc_error_response() {
        let mut server = McpServer::new(None).expect("server");
        let response = server
            .handle_message("{not json")
            .expect("parse error response");
        assert_eq!(error_code(&response), -32700);
    }

    #[test]
    fn notification_produces_no_response() {
        let mut server = McpServer::new(None).expect("server");
        assert!(server
            .handle_message(r#"{"jsonrpc":"2.0","method":"ping"}"#)
            .is_none());
        assert!(server
            .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none());
    }

    #[test]
    fn missing_request_members_are_invalid_even_without_an_id() {
        let mut server = McpServer::new(None).expect("server");
        for request in [r#"{}"#, r#"{"jsonrpc":"2.0"}"#] {
            let response = server
                .handle_message(request)
                .expect("invalid request response");
            assert_eq!(error_code(&response), -32600);
        }
    }

    #[test]
    fn wrong_jsonrpc_version_is_invalid_even_without_an_id() {
        let mut server = McpServer::new(None).expect("server");
        let response = server
            .handle_message(r#"{"jsonrpc":"1.0","method":"ping"}"#)
            .expect("invalid request response");
        assert_eq!(error_code(&response), -32600);
    }

    #[test]
    fn non_scalar_ids_are_invalid() {
        let mut server = McpServer::new(None).expect("server");
        for id in ["[]", "{}", "true", "false"] {
            let request = format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"ping"}}"#);
            let response = server
                .handle_message(&request)
                .expect("invalid request response");
            assert_eq!(error_code(&response), -32600);
        }
    }

    #[test]
    fn scalar_params_are_invalid() {
        let mut server = McpServer::new(None).expect("server");
        for params in [r#""bad""#, "1", "true", "false"] {
            let request =
                format!(r#"{{"jsonrpc":"2.0","id":1,"method":"ping","params":{params}}}"#);
            let response = server
                .handle_message(&request)
                .expect("invalid request response");
            assert_eq!(error_code(&response), -32600);
        }
    }

    #[test]
    fn valid_notifications_with_structured_or_null_params_are_silent() {
        let mut server = McpServer::new(None).expect("server");
        for request in [
            r#"{"jsonrpc":"2.0","method":"ping"}"#,
            r#"{"jsonrpc":"2.0","method":"ping","params":null}"#,
            r#"{"jsonrpc":"2.0","method":"ping","params":{}}"#,
            r#"{"jsonrpc":"2.0","method":"ping","params":[]}"#,
        ] {
            assert!(
                server.handle_message(request).is_none(),
                "valid notification wrote a response: {request}"
            );
        }
    }

    #[test]
    fn non_jsonrpc_2_request_is_invalid() {
        let mut server = McpServer::new(None).expect("server");
        for version in [json!("1.0"), json!(2.0), Value::Null] {
            let request = json!({"jsonrpc":version,"id":1,"method":"ping"}).to_string();
            let response = server
                .handle_message(&request)
                .expect("invalid request response");
            assert_eq!(error_code(&response), -32600);
        }
    }

    #[test]
    fn search_budget_must_be_positive_integer() {
        let mut server = McpServer::new(None).expect("server");
        for budget in [json!(0), json!("500"), json!(-1), json!(1.5)] {
            let response = server
                .handle_message(&search_call(9, budget))
                .expect("invalid params response");
            assert_eq!(error_code(&response), -32602);
        }
        let response = server
            .handle_message(&search_call(9, json!(1)))
            .expect("valid search response");
        assert!(serde_json::from_str::<Value>(&response)
            .unwrap()
            .get("result")
            .is_some());
    }

    #[test]
    fn append_timestamp_must_be_integer_when_present() {
        let mut server = McpServer::new(None).expect("server");
        for timestamp in [json!("123"), json!(1.5)] {
            let request = json!({
                "jsonrpc":"2.0",
                "id":2,
                "method":"tools/call",
                "params":{"name":"spanmdl_append","arguments":{"text":"hello","timestamp_epoch":timestamp}}
            })
            .to_string();
            let response = server
                .handle_message(&request)
                .expect("invalid params response");
            assert_eq!(error_code(&response), -32602);
        }
        let request = json!({
            "jsonrpc":"2.0",
            "id":2,
            "method":"tools/call",
            "params":{"name":"spanmdl_append","arguments":{"text":"hello","timestamp_epoch":123}}
        })
        .to_string();
        let response = server
            .handle_message(&request)
            .expect("valid append response");
        assert!(serde_json::from_str::<Value>(&response)
            .unwrap()
            .get("result")
            .is_some());
    }

    #[test]
    fn persistent_index_survives_a_restart() {
        let index_path = temp_index("restart");
        {
            let mut server = McpServer::new(Some(index_path.clone())).expect("first instance");
            let response = server
                .handle_message(&append_call(
                    1,
                    "Alice keeps her Zebraxylophone serial QX-9317.",
                ))
                .expect("append response");
            let payload = structured(&response);
            assert_eq!(payload["persisted"], json!(true));
            assert_eq!(payload["records"], json!(1));
        }
        assert!(
            crate::store::wal_path_for(&index_path).exists(),
            "append was not persisted through the WAL"
        );
        assert!(
            !index_path.exists(),
            "append rewrote the full index snapshot instead of using the WAL"
        );

        let mut server = McpServer::new(Some(index_path.clone())).expect("second instance");
        assert_eq!(server.record_count(), 1);
        let request = json!({
            "jsonrpc":"2.0",
            "id":7,
            "method":"tools/call",
            "params":{"name":"spanmdl_search","arguments":{"query":"Where is the Zebraxylophone QX-9317?","budget":500}}
        })
        .to_string();
        let response = server.handle_message(&request).expect("search response");
        let response: Value = serde_json::from_str(&response).unwrap();
        let result = &response["result"];
        assert!(result.get("structuredContent").is_none());
        assert_eq!(result["content"].as_array().unwrap().len(), 1);
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Zebraxylophone"), "{text}");
        assert!(crate::model::estimate_tokens(text) <= 500);
        for budget in [1, 8, 32, 64] {
            let response = server
                .handle_message(&search_call(8, json!(budget)))
                .unwrap();
            let value: Value = serde_json::from_str(&response).unwrap();
            let text = value["result"]["content"][0]["text"].as_str().unwrap();
            assert_eq!(text, search(&server.engine, "test", budget).rendered);
            assert!(crate::model::estimate_tokens(text) <= budget);
        }
    }

    #[test]
    fn index_path_tool_persists_and_reuses_untouched_files() {
        let directory =
            std::env::temp_dir().join(format!("spanmdl-mcp-{}-sync", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("create temp dir");
        fs::write(
            directory.join("notes.txt"),
            "The bronze ledger records serial NX-4411.",
        )
        .expect("fixture");
        // The index lives outside the tracked root so it never indexes itself.
        let index_directory = directory.with_extension("index");
        let _ = fs::remove_dir_all(&index_directory);
        fs::create_dir_all(&index_directory).expect("create index dir");
        let index_path = index_directory.join("index.spanmdl");

        let index_call = json!({
            "jsonrpc":"2.0",
            "id":5,
            "method":"tools/call",
            "params":{"name":"spanmdl_index_path","arguments":{"path":directory.display().to_string()}}
        })
        .to_string();

        let mut server = McpServer::new(Some(index_path.clone())).expect("first instance");
        let response = server.handle_message(&index_call).expect("index response");
        let first = structured(&response);
        assert_eq!(first["added"], json!(1));
        assert_eq!(first["records"], json!(1));
        let response = server.handle_message(&index_call).expect("index response");
        let second = structured(&response);
        assert_eq!(second["unchanged"], json!(1));
        assert_eq!(second["added"], json!(0));
        assert_eq!(second["records"], json!(1));
        drop(server);

        let mut reloaded = McpServer::new(Some(index_path.clone())).expect("second instance");
        assert_eq!(reloaded.record_count(), 1);
        assert_eq!(reloaded.index_path(), Some(index_path.as_path()));
        let status = json!({
            "jsonrpc":"2.0",
            "id":8,
            "method":"tools/call",
            "params":{"name":"spanmdl_status","arguments":{}}
        })
        .to_string();
        let response = reloaded.handle_message(&status).expect("status response");
        let payload = structured(&response);
        assert_eq!(payload["records"], json!(1));
        assert_eq!(payload["tracked_files"], json!(1));
        assert_eq!(
            payload["index_path"],
            json!(index_path.display().to_string())
        );
        let _ = fs::remove_dir_all(&directory);
    }

    #[test]
    fn maximum_json_budget_returns_evidence_on_wide_usize() {
        let mut server = McpServer::new(None).expect("server");
        let response = server
            .handle_message(&append_call(
                3,
                "Alice keeps her Zebraxylophone serial QX-9317 in the blue box.",
            ))
            .expect("append response");
        assert!(serde_json::from_str::<Value>(&response)
            .unwrap()
            .get("result")
            .is_some());

        let response = server
            .handle_message(&search_call_query(
                4,
                json!(u64::MAX),
                "Where is the Zebraxylophone QX-9317?",
            ))
            .expect("maximum budget response");
        let value: Value = serde_json::from_str(&response).unwrap();
        if usize::BITS >= 64 {
            let text = value["result"]["content"][0]["text"]
                .as_str()
                .expect("search text");
            assert!(
                text.contains("Zebraxylophone"),
                "maximum budget returned no evidence: {text}"
            );
        } else {
            assert_eq!(error_code(&response), -32602);
        }
    }

    #[test]
    fn append_without_index_path_is_memory_only() {
        let mut server = McpServer::new(None).expect("server");
        let response = server
            .handle_message(&append_call(3, "unrelated ledger line"))
            .expect("append response");
        let payload = structured(&response);
        assert_eq!(payload["records"], json!(1));
        assert_eq!(payload["persisted"], json!(false));
    }
}
