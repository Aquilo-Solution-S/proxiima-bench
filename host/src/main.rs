//! Benchmark MCP host for Proxiima v0.1.1+.
//!
//! Boots the exact `ProxiimaMcpApp` tool surface (same registry, same
//! migrations, same MCP dispatch) but swaps the OIDC authenticator for a
//! bench-only static-bearer authenticator, so a local harness can drive the
//! Streamable HTTP MCP endpoint without an OIDC issuer.
//!
//! Token grammar: `bench-v1.<uuid>` — the uuid is the authenticated subject,
//! and `X-Proxiima-Owner: <same-uuid>` (bare UUID, per Proxiima v0.1.x) selects
//! that subject's personal owner. Each benchmark case uses a fresh uuid, so
//! histories are isolated by Proxiima's own owner scoping and PostgreSQL RLS.
//!
//! Loopback only. Never deploy this binary: the authenticator trusts any
//! well-formed token.

use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use proxiima::vector_qdrant::QdrantVectorIndexConfig;
use proxiima::{EmbedCaps, Proxiima, RuntimeBuilder, ServedSurface, StorageProxiima};
use proxiima_core::embedding::{BoundEmbeddingClient, EmbeddingDim, SingleClientRouter};
use proxiima_core::{AuthError, AuthPath, Authenticator, AuthzContext, Credentials, UserId};
use proxiima_llm_openai_compat::{OpenAiCompatConfig, OpenAiCompatEmbeddingClient};
use proxiima_mcp::ProxiimaMcpApp;

const TOKEN_PREFIX: &str = "bench-v1.";
const DEFAULT_BIND: &str = "127.0.0.1:31415";
const DEFAULT_EMBED_MODEL: &str = "mistral-embed";
const DEFAULT_EMBED_BASE_URL: &str = "https://api.mistral.ai/v1";

struct BenchAuthenticator;

#[async_trait]
impl Authenticator for BenchAuthenticator {
    async fn authenticate(&self, creds: &Credentials) -> Result<AuthzContext, AuthError> {
        let Credentials::Bearer(token) = creds;
        let raw = token
            .strip_prefix(TOKEN_PREFIX)
            .ok_or(AuthError::InvalidCredentials)?;
        let subject: uuid::Uuid = raw.parse().map_err(|_| AuthError::InvalidCredentials)?;
        Ok(AuthzContext::for_subject(
            UserId::new(subject),
            AuthPath::HostBearer,
        ))
    }
}

fn first_non_empty_env(names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| {
        std::env::var(name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    })
}

fn build_receipt_json() -> String {
    format!(
        "{{\"package\":\"{}\",\"version\":\"{}\",\"proxiima_git_head\":\"{}\",\"proxiima_git_dirty\":{},\"bench_git_head\":\"{}\",\"bench_git_dirty\":{},\"cargo_lock_sha256\":\"{}\",\"profile\":\"{}\",\"built_at_utc\":\"{}\"}}",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION"),
        env!("BUILD_PROXIIMA_GIT_HEAD"),
        env!("BUILD_PROXIIMA_GIT_DIRTY"),
        env!("BUILD_BENCH_GIT_HEAD"),
        env!("BUILD_BENCH_GIT_DIRTY"),
        env!("BUILD_CARGO_LOCK_SHA256"),
        env!("BUILD_PROFILE"),
        env!("BUILD_BUILT_AT_UTC"),
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|arg| arg == "--build-receipt") {
        println!("{}", build_receipt_json());
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new(
                    "info,rmcp::transport::worker=warn,\
                     rmcp::transport::streamable_http_server::tower=warn",
                )
            }),
        )
        .try_init()
        .ok();
    tracing::info!(receipt = %build_receipt_json(), "host build receipt");

    let database_url = first_non_empty_env(&["DATABASE_URL", "PROXIIMA_DATABASE_URL"])
        .ok_or("DATABASE_URL (or PROXIIMA_DATABASE_URL) is required (postgres with pgvector)")?;
    let platform_database_url = first_non_empty_env(&["PROXIIMA_PLATFORM_DATABASE_URL"])
        .unwrap_or_else(|| database_url.clone());
    let store_number: u16 = first_non_empty_env(&["PROXIIMA_STORE_NUMBER"])
        .map(|raw| raw.parse::<u16>())
        .transpose()?
        .unwrap_or(1);
    let bind: SocketAddr = first_non_empty_env(&["BENCH_BIND", "PROXIMA_BENCH_BIND"])
        .unwrap_or_else(|| DEFAULT_BIND.to_string())
        .parse()?;
    if !bind.ip().is_loopback() {
        return Err("BENCH_BIND / PROXIMA_BENCH_BIND must be loopback".into());
    }

    // `PROXIIMA_QDRANT_URL` set: chunk vectors live in Qdrant, as in the hosted
    // home; unset: the store's own pgvector index serves. The kind is fixed
    // when a store is installed, so migrate and serve must agree.
    let qdrant = QdrantVectorIndexConfig::from_lookup(&|name: &str| std::env::var(name).ok())?;
    let with_vectors = |b: RuntimeBuilder| match qdrant.clone() {
        Some(config) => b.qdrant_vector_index(config),
        None => b,
    };
    tracing::info!(qdrant = ?qdrant, "vector index");

    // Proxiima v0.1.x separates schema migration from serving: migrate first so
    // a fresh benchmark database is ready before accepting MCP traffic.
    StorageProxiima::<ProxiimaMcpApp>::app()
        .from_env()
        .configure(|b| {
            with_vectors(
                b.database_url(database_url.clone())
                    .platform_database_url(platform_database_url.clone())
                    .store_number(store_number),
            )
        })
        .migrate()
        .await?;

    let mut app = Proxiima::<ProxiimaMcpApp>::app().from_env().configure(|b| {
        with_vectors(
            b.database_url(database_url)
                .platform_database_url(platform_database_url)
                .store_number(store_number)
                .authenticator(Arc::new(BenchAuthenticator))
                .served_surface(ServedSurface::All)
                .mcp_bind(bind),
        )
    });

    let api_key = first_non_empty_env(&[
        "PROXIIMA_EMBED_API_KEY",
        "PROXIMA_EMBED_API_KEY",
        "MISTRAL_API_KEY",
    ]);
    let base_override = first_non_empty_env(&[
        "PROXIIMA_EMBED_BASE_URL",
        "PROXIMA_EMBED_BASE_URL",
        "MISTRAL_API_BASE",
    ]);

    if api_key.is_some() || base_override.is_some() {
        let model = first_non_empty_env(&["PROXIIMA_EMBED_MODEL", "PROXIMA_EMBED_MODEL"])
            .unwrap_or_else(|| DEFAULT_EMBED_MODEL.to_string());
        let base = base_override.unwrap_or_else(|| DEFAULT_EMBED_BASE_URL.to_string());
        let dim: u32 = first_non_empty_env(&["PROXIIMA_EMBED_DIM", "PROXIMA_EMBED_DIM"])
            .map(|raw| raw.parse::<u32>())
            .transpose()?
            .unwrap_or(EmbeddingDim::D1024.width_u32());
        let matryoshka = first_non_empty_env(&["PROXIIMA_EMBED_MATRYOSHKA"])
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"));
        let client = OpenAiCompatEmbeddingClient::new(
            model,
            EmbedCaps::new(dim, matryoshka),
            OpenAiCompatConfig::new(base, api_key),
        )?;
        let bound = BoundEmbeddingClient::bind(Arc::new(client))?;
        let router = Arc::new(SingleClientRouter::new(bound));
        app = app.configure(|b| b.embedding_router(router));
        tracing::info!(
            dim,
            matryoshka,
            "embeddings: OpenAI-compatible client configured"
        );
    } else {
        tracing::warn!(
            "PROXIIMA_EMBED_BASE_URL / PROXIIMA_EMBED_API_KEY / MISTRAL_API_KEY not set — \
             degraded mode: lexical search only"
        );
    }

    let running = app.run().await?;
    let addr = running.mcp_addr().ok_or("MCP listener disabled")?;
    tracing::info!(addr = %addr, "proxiima-bench-host listening; POST http://{addr}/mcp");
    running.until_shutdown_signal().await?;
    Ok(())
}
