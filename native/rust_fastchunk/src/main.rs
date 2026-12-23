use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct InputDoc {
    text: String,
    source: Option<String>,
    chunk_size: usize,
    chunk_overlap: usize,
}

#[derive(Serialize)]
struct OutputChunk {
    text: String,
    source: Option<String>,
    chunk_index: usize,
}

fn chunk_text(text: &str, chunk_size: usize, chunk_overlap: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return vec![];
    }
    let size = chunk_size.max(1);
    let overlap = chunk_overlap.min(size.saturating_sub(1));
    let mut out = Vec::new();
    let mut start: usize = 0;
    let mut idx: usize = 0;
    while start < chars.len() {
        let end = (start + size).min(chars.len());
        let chunk: String = chars[start..end].iter().collect();
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
        if end == chars.len() {
            break;
        }
        start = end.saturating_sub(overlap);
        idx += 1;
        if idx > chars.len() + 5 { break; }
    }
    out
}

fn main() {
    let mut input = String::new();
    use std::io::Read;
    std::io::stdin().read_to_string(&mut input).expect("stdin");
    let doc: InputDoc = serde_json::from_str(&input).expect("json");
    let chunks = chunk_text(&doc.text, doc.chunk_size, doc.chunk_overlap);
    let result: Vec<OutputChunk> = chunks
        .into_iter()
        .enumerate()
        .map(|(i, text)| OutputChunk { text, source: doc.source.clone(), chunk_index: i })
        .collect();
    println!("{}", serde_json::to_string(&result).unwrap());
}
