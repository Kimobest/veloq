use crate::bench::{run_benchmark, BenchParams};
use crate::index::{Document, SearchMode, SearchRequest, VeloqIndex};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

#[derive(Clone)]
pub struct AppState {
    pub index: Arc<RwLock<VeloqIndex>>,
    pub persist_path: Option<PathBuf>,
}

/// Build the Pure-Rust JSON Axum Router.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(api_root))
        .route("/api/health", get(health))
        .route("/api/stats", get(stats))
        .route("/api/search", get(search_get).post(search_post))
        .route("/api/documents", get(list_documents).post(upsert_document))
        .route("/api/documents/:id", delete(delete_document))
        .route("/api/bench", post(run_bench_handler))
        .with_state(state)
}

/// Launch the Pure-Rust Axum JSON REST API server.
pub async fn serve(
    index: VeloqIndex,
    persist_path: Option<PathBuf>,
    host: &str,
    port: u16,
) -> crate::error::Result<()> {
    let state = AppState {
        index: Arc::new(RwLock::new(index)),
        persist_path,
    };
    let app = build_router(state);
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .map_err(|e| crate::error::VeloqError::Config(format!("invalid bind address: {e}")))?;

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn api_root() -> impl IntoResponse {
    Json(json!({
        "engine": "veloq",
        "version": env!("CARGO_PKG_VERSION"),
        "description": "Hybrid Vector (HNSW) + Okapi BM25 Search Engine REST API",
        "endpoints": [
            "GET  /api/health",
            "GET  /api/stats",
            "GET  /api/search?q=...&mode=hybrid&k=5",
            "POST /api/search",
            "GET  /api/documents",
            "POST /api/documents",
            "DELETE /api/documents/:id",
            "POST /api/bench"
        ]
    }))
}

async fn health() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "engine": "veloq",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn stats(State(state): State<AppState>) -> impl IntoResponse {
    let idx = state.index.read().expect("index lock poisoned");
    Json(idx.stats())
}

#[derive(Deserialize)]
struct SearchQueryParams {
    q: String,
    #[serde(default = "default_k")]
    k: usize,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    tag: Option<String>,
}

fn default_k() -> usize {
    5
}

async fn search_get(
    State(state): State<AppState>,
    Query(params): Query<SearchQueryParams>,
) -> Response {
    let mode = params
        .mode
        .as_deref()
        .and_then(SearchMode::from_name)
        .unwrap_or(SearchMode::Hybrid);

    let req = SearchRequest {
        query: Some(params.q),
        vector: None,
        top_k: params.k,
        mode,
        ef_search: None,
        rrf_k: 60.0,
        alpha: params.alpha.unwrap_or(0.55),
        tag: params.tag,
        source_prefix: None,
    };
    execute_search(&state, &req)
}

async fn search_post(State(state): State<AppState>, Json(req): Json<SearchRequest>) -> Response {
    execute_search(&state, &req)
}

fn execute_search(state: &AppState, req: &SearchRequest) -> Response {
    let idx = state.index.read().expect("index lock poisoned");
    match idx.search(req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ListParams {
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}
fn default_limit() -> usize {
    50
}

async fn list_documents(
    State(state): State<AppState>,
    Query(p): Query<ListParams>,
) -> impl IntoResponse {
    let idx = state.index.read().expect("index lock poisoned");
    let docs = idx.list_documents(p.limit.min(200), p.offset);
    Json(json!({
        "total": idx.active_docs(),
        "documents": docs,
    }))
}

#[derive(Deserialize)]
struct UpsertDocPayload {
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    metadata: HashMap<String, String>,
    #[serde(default)]
    vector: Option<Vec<f32>>,
}

#[derive(Serialize)]
struct UpsertAck {
    status: &'static str,
    id: String,
    active_docs: usize,
}

async fn upsert_document(
    State(state): State<AppState>,
    Json(payload): Json<UpsertDocPayload>,
) -> Response {
    let doc = Document {
        id: payload.id.clone(),
        title: if payload.title.is_empty() {
            payload.id.clone()
        } else {
            payload.title
        },
        content: payload.content,
        source: if payload.source.is_empty() {
            "api".into()
        } else {
            payload.source
        },
        tags: payload.tags,
        metadata: payload.metadata,
    };

    let mut idx = state.index.write().expect("index lock poisoned");
    if let Err(e) = idx.upsert_document(doc, payload.vector) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response();
    }

    if let Some(path) = &state.persist_path {
        let _ = idx.save(path);
    }

    (
        StatusCode::OK,
        Json(UpsertAck {
            status: "indexed",
            id: payload.id,
            active_docs: idx.active_docs(),
        }),
    )
        .into_response()
}

async fn delete_document(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let mut idx = state.index.write().expect("index lock poisoned");
    let existed = idx.delete_document(&id);
    if existed {
        if let Some(path) = &state.persist_path {
            let _ = idx.save(path);
        }
        (
            StatusCode::OK,
            Json(json!({ "status": "deleted", "id": id, "active_docs": idx.active_docs() })),
        )
            .into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("document '{id}' not found") })),
        )
            .into_response()
    }
}

async fn run_bench_handler(Json(mut params): Json<BenchParams>) -> Response {
    params.num_vectors = params.num_vectors.clamp(200, 30_000);
    params.dim = params.dim.clamp(16, 512);
    params.num_queries = params.num_queries.clamp(10, 500);
    params.top_k = params.top_k.clamp(1, 50);

    let handle = tokio::task::spawn_blocking(move || run_benchmark(&params));
    match handle.await {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}
