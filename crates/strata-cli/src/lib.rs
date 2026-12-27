//! Library half of the `strata` command line (spec S14): pieces that are testable without a terminal.

pub mod bench;
pub mod bench_url;
pub mod catalog;
pub mod connect;
pub mod cpuset;
pub mod doctor;
pub mod download;
pub mod fsutil;
pub mod http;
pub mod launch;
mod mcp_choice;
pub mod mcp_server;
pub mod models;
pub mod monitor;
pub mod presets;
pub mod runstate;
pub mod tune;
pub mod update;
