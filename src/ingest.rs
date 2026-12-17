use crate::error::Result;
use crate::index::{Document, VeloqIndex};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::{DirEntry, WalkDir};

const DEFAULT_EXTENSIONS: &[&str] = &[
    "md", "markdown", "txt", "rs", "py", "js", "ts", "tsx", "jsx", "json", "toml", "yaml", "yml",
    "csv", "sql", "html", "css", "go", "java", "c", "cpp", "h", "hpp", "sh", "ps1", "rb", "php",
];

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".idea",
    ".vscode",
];

/// Configuration for recursive file ingestion and chunking.
#[derive(Debug, Clone)]
pub struct IngestConfig {
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub max_file_bytes: u64,
    pub extensions: Vec<String>,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            chunk_size: 900,
            chunk_overlap: 140,
            max_file_bytes: 2 * 1024 * 1024, // 2 MiB per text file
            extensions: DEFAULT_EXTENSIONS.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// Summary returned after ingesting a directory or file.
#[derive(Debug, Clone)]
pub struct IngestSummary {
    pub files_scanned: usize,
    pub chunks_indexed: usize,
    pub total_bytes: u64,
}

/// Recursively walk `root`, split text/code files into overlapping chunks in parallel,
/// and insert them into `index`.
pub fn ingest_path<P: AsRef<Path>>(
    index: &mut VeloqIndex,
    root: P,
    cfg: &IngestConfig,
) -> Result<IngestSummary> {
    let root = root.as_ref();
    let files = collect_files(root, cfg);

    let file_chunks: Vec<(u64, Vec<Document>)> = files
        .par_iter()
        .filter_map(|path| read_and_chunk_file(path, root, cfg))
        .collect();

    let files_scanned = file_chunks.len();
    let mut total_bytes = 0u64;
    let mut all_docs = Vec::new();
    for (bytes, docs) in file_chunks {
        total_bytes += bytes;
        all_docs.extend(docs);
    }

    let items: Vec<(Document, Option<Vec<f32>>)> =
        all_docs.into_iter().map(|d| (d, None)).collect();
    let chunks_indexed = index.upsert_batch_parallel(items)?;

    Ok(IngestSummary {
        files_scanned,
        chunks_indexed,
        total_bytes,
    })
}

fn collect_files(root: &Path, cfg: &IngestConfig) -> Vec<PathBuf> {
    if root.is_file() {
        return vec![root.to_path_buf()];
    }

    let is_allowed_dir = |entry: &DirEntry| -> bool {
        if entry.depth() == 0 {
            return true;
        }
        if entry.file_type().is_dir() {
            if let Some(name) = entry.file_name().to_str() {
                return !IGNORED_DIRS.contains(&name);
            }
        }
        true
    };

    WalkDir::new(root)
        .into_iter()
        .filter_entry(is_allowed_dir)
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter(|e| {
            let ext_ok = e
                .path()
                .extension()
                .and_then(|x| x.to_str())
                .map(|x| {
                    let lc = x.to_ascii_lowercase();
                    cfg.extensions.iter().any(|allowed| allowed == &lc)
                })
                .unwrap_or(false);
            let size_ok = e
                .metadata()
                .map(|m| m.len() <= cfg.max_file_bytes && m.len() > 0)
                .unwrap_or(false);
            ext_ok && size_ok
        })
        .map(|e| e.into_path())
        .collect()
}

fn read_and_chunk_file(
    path: &Path,
    root: &Path,
    cfg: &IngestConfig,
) -> Option<(u64, Vec<Document>)> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let byte_len = raw.len() as u64;
    let rel_path = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    let source = if rel_path.is_empty() {
        path.file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "file".into())
    } else {
        rel_path
    };

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("txt")
        .to_ascii_lowercase();

    let title = extract_title(trimmed, path);
    let chunks = chunk_text(trimmed, cfg.chunk_size, cfg.chunk_overlap);
    let total_chunks = chunks.len();

    let docs = chunks
        .into_iter()
        .enumerate()
        .map(|(i, chunk)| {
            let id = if total_chunks == 1 {
                source.clone()
            } else {
                format!("{source}#chunk-{}", i + 1)
            };
            let chunk_title = if total_chunks == 1 {
                title.clone()
            } else {
                format!("{title} (part {}/{})", i + 1, total_chunks)
            };
            let mut metadata = HashMap::new();
            metadata.insert("ext".into(), ext.clone());
            metadata.insert("chunk".into(), (i + 1).to_string());
            metadata.insert("total_chunks".into(), total_chunks.to_string());

            Document {
                id,
                title: chunk_title,
                content: chunk,
                source: source.clone(),
                tags: vec![ext.clone()],
                metadata,
            }
        })
        .collect();

    Some((byte_len, docs))
}

fn extract_title(content: &str, path: &Path) -> String {
    for line in content.lines().take(5) {
        let l = line.trim();
        if let Some(heading) = l.strip_prefix("# ") {
            let clean = heading.trim();
            if !clean.is_empty() {
                return clean.to_string();
            }
        }
    }
    path.file_stem()
        .map(|s| s.to_string_lossy().replace(['_', '-'], " "))
        .unwrap_or_else(|| "Untitled".into())
}

/// Split text cleanly on paragraph/sentence/word boundaries with character overlap.
pub fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let chunk_size = chunk_size.max(120);
    let overlap = overlap.min(chunk_size / 2);

    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= chunk_size {
        return vec![text.trim().to_string()];
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < chars.len() {
        let hard_end = (start + chunk_size).min(chars.len());
        let mut end = hard_end;

        // Try to snap to a clean paragraph, newline, or sentence boundary in the last 25%
        if hard_end < chars.len() {
            let min_snap = start + (chunk_size * 3) / 4;
            let mut snapped = None;
            for i in (min_snap..hard_end).rev() {
                if chars[i] == '\n' || chars[i] == '.' || chars[i] == '!' || chars[i] == '?' {
                    snapped = Some(i + 1);
                    break;
                }
            }
            if let Some(pos) = snapped {
                end = pos;
            } else {
                // Fall back to whitespace boundary
                for i in (min_snap..hard_end).rev() {
                    if chars[i].is_whitespace() {
                        end = i;
                        break;
                    }
                }
            }
        }

        let slice: String = chars[start..end].iter().collect();
        let trimmed = slice.trim().to_string();
        if !trimmed.is_empty() {
            chunks.push(trimmed);
        }

        if end >= chars.len() {
            break;
        }
        start = end.saturating_sub(overlap);
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunking_preserves_content_with_overlap() {
        let text = "Paragraph one explains HNSW graphs in detail. ".repeat(30);
        let chunks = chunk_text(&text, 300, 60);
        assert!(chunks.len() >= 3);
        assert!(chunks.iter().all(|c| !c.is_empty()));
    }
}
