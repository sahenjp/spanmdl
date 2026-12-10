use crate::abstain::Verdict;
use crate::mdl::SearchOutput;
use crate::model::{estimate_tokens, Record, SpanEngine};
use crate::span::ExtractedSpan;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const MAX_SEMANTIC_FALLBACK_SPANS: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingConfig {
    pub url: String,
    pub model: Option<String>,
}

struct EmbeddingClient {
    host: String,
    port: u16,
    path: String,
    model: Option<String>,
}

impl EmbeddingClient {
    fn new(config: &EmbeddingConfig) -> Result<Self, String> {
        let (host, port, path) = parse_embedding_url(&config.url)?;
        Ok(Self {
            host,
            port,
            path,
            model: config.model.clone(),
        })
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let mut request = serde_json::Map::new();
        request.insert(
            "input".to_owned(),
            Value::Array(inputs.iter().map(|input| json!(input)).collect()),
        );
        request.insert("encoding_format".to_owned(), json!("float"));
        if let Some(model) = &self.model {
            request.insert("model".to_owned(), json!(model));
        }
        let body =
            serde_json::to_vec(&Value::Object(request)).map_err(|error| error.to_string())?;
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))
            .map_err(|error| format!("{}:{}: {error}", self.host, self.port))?;
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .map_err(|error| error.to_string())?;
        stream
            .set_write_timeout(Some(Duration::from_secs(15)))
            .map_err(|error| error.to_string())?;
        write!(
            stream,
            "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.path,
            self.host,
            self.port,
            body.len()
        )
        .and_then(|()| stream.write_all(&body))
        .and_then(|()| stream.flush())
        .map_err(|error| format!("{}:{}: {error}", self.host, self.port))?;
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .map_err(|error| format!("{}:{}: {error}", self.host, self.port))?;
        let (status, response_body) = parse_http_response(&raw)?;
        if !(200..300).contains(&status) {
            let detail = String::from_utf8_lossy(&response_body)
                .chars()
                .take(240)
                .collect::<String>();
            return Err(format!("embedding server returned HTTP {status}: {detail}"));
        }
        parse_embedding_response(&response_body, inputs.len())
    }
}

fn parse_embedding_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| "embedding URL must use http:// (local plaintext HTTP only)".to_owned())?;
    let (authority, path) = match rest.find('/') {
        Some(position) => (&rest[..position], &rest[position..]),
        None => (rest, "/v1/embeddings"),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err("embedding URL must be http://host[:port]/v1/embeddings".to_owned());
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err("embedding URL has an unterminated IPv6 host".to_owned());
        };
        let host = &rest[..end];
        let tail = &rest[end + 1..];
        let port = if let Some(port) = tail.strip_prefix(':') {
            port.parse::<u16>()
                .map_err(|_| "embedding URL has an invalid port".to_owned())?
        } else if tail.is_empty() {
            80
        } else {
            return Err("embedding URL has invalid IPv6 authority".to_owned());
        };
        (host.to_owned(), port)
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        if host.contains(':') {
            return Err("IPv6 embedding hosts must use [addr]:port".to_owned());
        }
        (
            host.to_owned(),
            port.parse::<u16>()
                .map_err(|_| "embedding URL has an invalid port".to_owned())?,
        )
    } else {
        (authority.to_owned(), 80)
    };
    if host.is_empty() {
        return Err("embedding URL has an empty host".to_owned());
    }
    Ok((host, port, path.to_owned()))
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn decode_chunked_body(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut position = 0usize;
    loop {
        let Some(line_end) = body[position..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map(|index| position + index)
        else {
            return Err("embedding server sent a truncated chunk header".to_owned());
        };
        let size_text = std::str::from_utf8(&body[position..line_end])
            .map_err(|_| "embedding server sent a non-UTF-8 chunk header".to_owned())?;
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| "embedding server sent an invalid chunk size".to_owned())?;
        position = line_end + 2;
        if size == 0 {
            break;
        }
        if body.len() < position + size + 2 {
            return Err("embedding server sent a truncated chunk".to_owned());
        }
        out.extend_from_slice(&body[position..position + size]);
        position += size;
        if body[position..position + 2] != *b"\r\n" {
            return Err("embedding server sent a malformed chunk terminator".to_owned());
        }
        position += 2;
    }
    Ok(out)
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, Vec<u8>), String> {
    let Some(header_end) = find_subsequence(raw, b"\r\n\r\n") else {
        return Err("embedding server returned an incomplete HTTP response".to_owned());
    };
    let header = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| "embedding server returned non-UTF-8 HTTP headers".to_owned())?;
    let mut lines = header.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|status| status.parse::<u16>().ok())
        .ok_or_else(|| "embedding server returned a malformed HTTP status".to_owned())?;
    let mut content_length = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            content_length = value.trim().parse::<usize>().ok();
        } else if name.trim().eq_ignore_ascii_case("transfer-encoding") {
            chunked = value
                .split(',')
                .any(|coding| coding.trim().eq_ignore_ascii_case("chunked"));
        }
    }
    let body = &raw[header_end + 4..];
    if chunked {
        return Ok((status, decode_chunked_body(body)?));
    }
    if let Some(length) = content_length {
        if body.len() < length {
            return Err("embedding server returned a truncated HTTP body".to_owned());
        }
        return Ok((status, body[..length].to_vec()));
    }
    Ok((status, body.to_vec()))
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    embedding: Vec<f32>,
    index: Option<usize>,
}

fn parse_embedding_response(body: &[u8], expected: usize) -> Result<Vec<Vec<f32>>, String> {
    let response: EmbeddingResponse = serde_json::from_slice(body)
        .map_err(|error| format!("embedding server returned invalid JSON: {error}"))?;
    let mut embeddings: Vec<Option<Vec<f32>>> = (0..expected).map(|_| None).collect();
    for (position, item) in response.data.into_iter().enumerate() {
        let index = item.index.unwrap_or(position);
        if index < expected {
            embeddings[index] = Some(item.embedding);
        }
    }
    let mut out = Vec::with_capacity(expected);
    for (index, embedding) in embeddings.into_iter().enumerate() {
        let Some(embedding) = embedding else {
            return Err(format!("embedding server omitted input index {index}"));
        };
        out.push(embedding);
    }
    let dimension = out.first().map(Vec::len).unwrap_or(0);
    if dimension == 0
        || out.iter().any(|embedding| embedding.len() != dimension)
        || out
            .iter()
            .any(|embedding| embedding.iter().any(|value| !value.is_finite()))
    {
        return Err("embedding server returned inconsistent embedding dimensions".to_owned());
    }
    Ok(out)
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
    let mut dot = 0.0;
    let mut left_norm = 0.0;
    let mut right_norm = 0.0;
    for (&left, &right) in left.iter().zip(right) {
        let left = f64::from(left);
        let right = f64::from(right);
        dot += left * right;
        left_norm += left * left;
        right_norm += right * right;
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm.sqrt() * right_norm.sqrt())
    }
}

fn prefix_within_tokens(text: &str, token_cap: usize) -> &str {
    let trimmed = text.trim_end();
    if estimate_tokens(trimmed) <= token_cap {
        return trimmed;
    }
    let mut end = trimmed.len();
    while end > 0 {
        let piece = trimmed[..end].trim_end();
        let tokens = estimate_tokens(piece);
        if tokens <= token_cap {
            return piece;
        }
        let trim_bytes = ((tokens - token_cap) * 2).max(1);
        end = piece.len().saturating_sub(trim_bytes);
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
    }
    ""
}

fn fallback_span(
    record_index: usize,
    record: &Record,
    byte_end: usize,
    score: f64,
) -> Option<ExtractedSpan> {
    let raw = record.text.get(..byte_end)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let byte_start = raw.len() - raw.trim_start().len();
    let byte_end = byte_start + trimmed.len();
    Some(ExtractedSpan {
        record_index,
        record_id: record.id.clone(),
        source: record.source.clone(),
        session_id: record.session_id.clone(),
        timestamp_epoch: record.timestamp_epoch,
        timestamp_label: record.timestamp_label.clone(),
        line_start: record.line_number_at(byte_start),
        line_end: record.line_number_at(byte_end.saturating_sub(1).max(byte_start)),
        byte_start,
        byte_end,
        score,
        bridge: false,
        text: trimmed.to_owned(),
    })
}

fn fallback_block(
    engine: &SpanEngine,
    ranked: &[(usize, f64)],
    token_budget: usize,
) -> Option<(String, Vec<ExtractedSpan>)> {
    let mut block = "[Semantic Fallback]\n".to_owned();
    let mut spans = Vec::new();
    for &(record_index, score) in ranked.iter().take(MAX_SEMANTIC_FALLBACK_SPANS) {
        let Some(record) = engine.record(record_index) else {
            continue;
        };
        let line_overhead = estimate_tokens("- \n");
        let text_cap = token_budget
            .saturating_sub(estimate_tokens(&block))
            .saturating_sub(line_overhead);
        if text_cap == 0 {
            break;
        }
        let mut piece = prefix_within_tokens(&record.text, text_cap);
        while !piece.is_empty() {
            let line = format!("- {piece}\n");
            let mut candidate = block.clone();
            candidate.push_str(&line);
            if estimate_tokens(&candidate) <= token_budget {
                if let Some(span) = fallback_span(record_index, record, piece.len(), score) {
                    block = candidate;
                    spans.push(span);
                }
                break;
            }
            let next_cap = estimate_tokens(piece).saturating_sub(1);
            if next_cap == 0 {
                break;
            }
            piece = prefix_within_tokens(piece, next_cap);
        }
    }
    if spans.is_empty() {
        None
    } else {
        Some((block, spans))
    }
}

fn insert_before_verdict(rendered: &str, block: &str) -> String {
    if let Some(position) = rendered.find("[Verdict]") {
        let mut combined = String::with_capacity(rendered.len() + block.len());
        combined.push_str(&rendered[..position]);
        combined.push_str(block);
        combined.push_str(&rendered[position..]);
        combined
    } else {
        let mut combined = rendered.to_owned();
        combined.push_str(block);
        combined
    }
}

pub fn apply_embedding_fallback(
    engine: &SpanEngine,
    output: &mut SearchOutput,
    config: &EmbeddingConfig,
) -> Result<bool, String> {
    if output.verdict != Verdict::Abstain || engine.records.is_empty() {
        return Ok(false);
    }
    let remaining = output
        .budget_tokens
        .saturating_sub(estimate_tokens(&output.rendered));
    if remaining < estimate_tokens("[Semantic Fallback]\n- x\n") {
        return Ok(false);
    }

    let candidates: Vec<usize> = engine
        .records
        .iter()
        .enumerate()
        .filter_map(|(index, record)| (!record.text.trim().is_empty()).then_some(index))
        .collect();
    if candidates.is_empty() {
        return Ok(false);
    }
    let mut inputs = Vec::with_capacity(candidates.len() + 1);
    inputs.push(output.query.as_str());
    inputs.extend(
        candidates
            .iter()
            .map(|&index| engine.records[index].text.as_str()),
    );
    let client = EmbeddingClient::new(config)?;
    let embeddings = client.embed_batch(&inputs)?;
    let query_embedding = &embeddings[0];
    let mut ranked: Vec<(usize, f64)> = candidates
        .into_iter()
        .enumerate()
        .map(|(embedding_index, record_index)| {
            (
                record_index,
                cosine_similarity(query_embedding, &embeddings[embedding_index + 1]),
            )
        })
        .collect();
    ranked.sort_by(|(left_index, left_score), (right_index, right_score)| {
        right_score
            .total_cmp(left_score)
            .then(left_index.cmp(right_index))
    });
    let Some((block, spans)) = fallback_block(engine, &ranked, remaining) else {
        return Ok(false);
    };
    output.rendered = insert_before_verdict(&output.rendered, &block);
    output.spans.extend(spans);
    output.estimated_tokens = estimate_tokens(&output.rendered);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdl::search;
    use crate::model::RecordInput;
    use std::net::{SocketAddr, TcpListener};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread::JoinHandle;

    struct MockEmbeddingServer {
        address: SocketAddr,
        requests: Arc<AtomicUsize>,
        shutdown: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockEmbeddingServer {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
            let address = listener.local_addr().expect("mock server address");
            let requests = Arc::new(AtomicUsize::new(0));
            let shutdown = Arc::new(AtomicBool::new(false));
            let thread_requests = Arc::clone(&requests);
            let thread_shutdown = Arc::clone(&shutdown);
            let handle = std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if thread_shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(mut stream) = stream else {
                        break;
                    };
                    if thread_shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    handle_mock_request(&mut stream, &thread_requests);
                }
            });
            Self {
                address,
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn url(&self) -> String {
            format!("http://{}/v1/embeddings", self.address)
        }

        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl Drop for MockEmbeddingServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(self.address);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn read_mock_request(stream: &mut TcpStream) -> Vec<u8> {
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set mock timeout");
        let mut raw = Vec::new();
        let mut buffer = [0u8; 4096];
        let mut expected_total = None;
        loop {
            let read = stream.read(&mut buffer).expect("read mock request");
            if read == 0 {
                break;
            }
            raw.extend_from_slice(&buffer[..read]);
            if expected_total.is_none() {
                if let Some(header_end) = find_subsequence(&raw, b"\r\n\r\n") {
                    let header = String::from_utf8_lossy(&raw[..header_end]);
                    let length = header
                        .split("\r\n")
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().ok())?
                        })
                        .expect("mock request content length");
                    expected_total = Some(header_end + 4 + length);
                }
            }
            if expected_total.is_some_and(|total| raw.len() >= total) {
                break;
            }
        }
        raw
    }

    fn handle_mock_request(stream: &mut TcpStream, requests: &AtomicUsize) {
        let raw = read_mock_request(stream);
        let Some(header_end) = find_subsequence(&raw, b"\r\n\r\n") else {
            return;
        };
        let body_start = header_end + 4;
        let request: Value = serde_json::from_slice(&raw[body_start..]).expect("request JSON");
        let inputs = request["input"].as_array().expect("input array");
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let text = input.as_str().unwrap_or("");
                let embedding = if text.contains("ペット") || text.contains("柴犬") {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                };
                json!({"index":index,"embedding":embedding})
            })
            .collect();
        requests.fetch_add(1, Ordering::SeqCst);
        let body = json!({"data":data}).to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .and_then(|()| stream.flush())
        .expect("write mock response");
    }

    fn japanese_engine() -> SpanEngine {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "pet-log".into(),
            source: "memory".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "柴犬は朝に公園を散歩しました。".into(),
        });
        engine
    }

    #[test]
    fn abstain_query_recovers_zero_overlap_synonym_through_semantic_fallback() {
        let server = MockEmbeddingServer::start();
        let engine = japanese_engine();
        let mut output = search(&engine, "ペット", 500);
        assert_eq!(output.verdict, Verdict::Abstain);
        let config = EmbeddingConfig {
            url: server.url(),
            model: Some("mock-embedding".into()),
        };

        let applied =
            apply_embedding_fallback(&engine, &mut output, &config).expect("semantic fallback");
        assert!(applied);
        assert_eq!(server.request_count(), 1);
        assert!(
            output.rendered.contains("[Semantic Fallback]"),
            "fallback header missing: {}",
            output.rendered
        );
        assert!(
            output.rendered.contains("柴犬は朝に公園を散歩しました。"),
            "zero-overlap synonym record missing: {}",
            output.rendered
        );
        assert!(output
            .spans
            .iter()
            .any(|span| span.text.contains("柴犬は朝に公園を散歩しました。")));
        assert!(output.estimated_tokens <= output.budget_tokens);
        assert!(
            output.rendered.find("[Semantic Fallback]") < output.rendered.find("[Verdict]"),
            "fallback block must precede the verdict: {}",
            output.rendered
        );
    }

    #[test]
    fn grounded_query_never_calls_the_embedding_server() {
        let server = MockEmbeddingServer::start();
        let engine = japanese_engine();
        let mut output = search(&engine, "柴犬は朝に", 500);
        assert_eq!(output.verdict, Verdict::Grounded);
        let config = EmbeddingConfig {
            url: server.url(),
            model: None,
        };

        let applied = apply_embedding_fallback(&engine, &mut output, &config)
            .expect("grounded query should skip fallback");
        assert!(!applied);
        assert_eq!(server.request_count(), 0);
        assert!(!output.rendered.contains("[Semantic Fallback]"));
    }

    #[test]
    fn embedding_url_parser_accepts_host_port_and_defaults() {
        assert_eq!(
            parse_embedding_url("http://127.0.0.1:8080/v1/embeddings").expect("parse URL"),
            ("127.0.0.1".to_owned(), 8080, "/v1/embeddings".to_owned())
        );
        assert_eq!(
            parse_embedding_url("http://localhost").expect("parse default URL"),
            ("localhost".to_owned(), 80, "/v1/embeddings".to_owned())
        );
        assert!(parse_embedding_url("https://127.0.0.1/v1/embeddings").is_err());
    }
}
