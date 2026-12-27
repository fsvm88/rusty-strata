//! HTTP API server over an [`Engine`](crate::engine::Engine) (spec S12): OpenAI-compatible chat completions, models and health.

pub mod anthropic;
pub mod cpu;
pub mod device;
#[cfg(any(feature = "gpu", feature = "hip", feature = "vulkan", test))]
mod device_seq;
pub mod engine;
pub mod error;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod hardware;
#[cfg(feature = "hip")]
pub mod hip;
pub mod hook;
pub mod logging;
pub mod mcp;
pub mod metrics;
pub mod offload_device;
mod offload_profile;
pub mod openai;
pub mod prompt;
pub mod prompt_cache;
pub mod reply;
pub mod request_log;
pub mod responses;
pub mod security;
pub mod slots;
pub mod spec_support;
pub mod stop;
pub mod structured;
pub mod think;
pub mod toolcall;
pub mod vram_governor;
#[cfg(feature = "vulkan")]
pub mod vulkan;
pub mod webapp;

mod admin;
mod auth;
mod chat;
mod chat_mcp;
mod config;
mod generation;
mod guard;
mod info;
mod mcp_loop;
mod messages;
mod metrics_api;
mod pages;
mod prepare;
mod reply_route;
mod responses_api;
mod router;
mod sampling_limits;
mod slot_actions;
mod state;
mod stream;

pub use axum::Router;
pub use config::{SamplingDefaults, ServerConfig};
pub use prepare::{encode_prompt, template_special_vars};
pub use router::{INFERENCE_BODY_BYTES, INFERENCE_CONCURRENCY, MAX_BODY_BYTES, router};

use generation::Out;
use think::Kind;

/// Serves `app` on `listener` until the process receives Ctrl-C or, on Unix, SIGTERM (what `strata stop` sends), so
/// the process returns normally and the log guard and the record writer flush.
///
/// # Errors
/// I/O errors from the listener.
pub async fn serve(listener: tokio::net::TcpListener, app: Router) -> std::io::Result<()> {
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
}

/// Resolves on Ctrl-C or (Unix) SIGTERM.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}
