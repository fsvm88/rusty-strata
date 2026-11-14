//! Decisions behind `strata launch` (spec S14-R002..R006): what to do about a running server, network exposure, keys.

use std::io::Read;
use std::path::PathBuf;

use crate::runstate::RunState;

/// Parses a context length: a whole number of tokens, or a number of Ki tokens (`32k`, `64k`, `128K`).
///
/// # Errors
/// A sentence saying what is accepted.
pub fn parse_context(text: &str) -> Result<u64, String> {
    let t = text.trim();
    let (digits, mult) = match t.strip_suffix(['k', 'K']) {
        Some(d) => (d, 1024u64),
        None => (t, 1),
    };
    let n: u64 = digits
        .parse()
        .map_err(|_| format!("context {text:?} is not a number of tokens (use 8192 or 32k)"))?;
    n.checked_mul(mult)
        .filter(|&v| v > 0 && v <= 1 << 30)
        .ok_or_else(|| format!("context {text:?} is out of range (1 token to 1Gi tokens)"))
}

/// Who may reach the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Only this computer (127.0.0.1).
    Local,
    /// The local network (all interfaces); an API key is generated unless refused.
    Lan,
}

impl Access {
    /// The name used in state files and output.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Lan => "lan",
        }
    }
}

/// What the user asked for.
#[derive(Debug, Clone)]
pub struct Wanted {
    /// Port.
    pub port: u16,
    /// Model path.
    pub model: PathBuf,
    /// Context length.
    pub context: u64,
    /// Exposure.
    pub access: Access,
    /// Hash of every other forwarded setting (spec S14-R003). `None` compares only the three older fields, for a
    /// caller that has no resolved settings to offer.
    pub settings: Option<String>,
}

/// SHA-256 of a setting list (each part NUL-separated), hex. The settings are hashed so the state file never carries a
/// second copy of a secret (the API key is already in `api_key` with mode 0600) and so `--status` can say "different
/// settings" without printing them.
#[must_use]
pub fn settings_hash(parts: &[String]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update([0]);
    }
    format!("{:x}", h.finalize())
}

/// SHA-256 of a file's bytes, hex; `None` when it cannot be read. A config file is small, so hashing it is cheap and
/// catches an edit the resolved flags do not show (a `server.*` or MCP entry).
#[must_use]
pub fn file_hash(path: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(format!("{:x}", h.finalize()))
}

/// What `launch` should do.
#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    /// Nothing runs on that port: start.
    Start,
    /// The same server already runs: print its addresses.
    AlreadyRunning,
    /// Stop the running one first, then start.
    RestartFirst,
    /// Different choices and no `--restart`: refuse with this one line.
    Conflict(String),
}

/// Compares the request with the server already on that port (spec S14-R003).
#[must_use]
pub fn decide(running: Option<&RunState>, want: &Wanted, restart: bool) -> Decision {
    let Some(r) = running else {
        return Decision::Start;
    };
    if restart {
        return Decision::RestartFirst;
    }
    let same = r.model == want.model.display().to_string()
        && r.context == want.context
        && r.access == want.access.name()
        // an old state file has no settings hash: compare what it has, as before
        && match (&r.settings, &want.settings) {
            (Some(have), Some(want)) => have == want,
            _ => true,
        };
    if same {
        Decision::AlreadyRunning
    } else {
        Decision::Conflict(format!(
            "{} is already running on port {} ({} context, {} access{}); use --restart to replace it or --port for a second server",
            r.model,
            r.port,
            r.context,
            r.access,
            if r.settings.is_some() && r.settings != want.settings {
                ", other settings differ"
            } else {
                ""
            }
        ))
    }
}

/// Where to bind and which key to require.
#[derive(Debug, Clone)]
pub struct Network {
    /// Bind address.
    pub host: String,
    /// API key, if any.
    pub api_key: Option<String>,
}

/// A fresh random key (32 hex characters from the operating system's randomness).
///
/// # Errors
/// When `/dev/urandom` cannot be read: no key is better than a weak one.
pub fn new_key() -> std::io::Result<String> {
    let mut b = [0u8; 16];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// Host and key from the flags (spec S14-R006). `lan` generates a key unless `no_key`; `new_key_flag` forces one.
///
/// # Errors
/// When a key has to be generated and the operating system's randomness cannot be read.
pub fn resolve_network(
    access: Access,
    given_key: Option<String>,
    no_key: bool,
    new_key_flag: bool,
) -> std::io::Result<Network> {
    let host = match access {
        Access::Local => "127.0.0.1",
        Access::Lan => "0.0.0.0",
    };
    let api_key = if no_key {
        None
    } else if let Some(k) = given_key {
        Some(k)
    } else if new_key_flag || access == Access::Lan {
        Some(new_key()?)
    } else {
        None
    };
    Ok(Network {
        host: host.into(),
        api_key,
    })
}

/// `abcd…wxyz`; short keys are hidden entirely.
#[must_use]
pub fn mask_key(key: &str) -> String {
    let n = key.chars().count();
    if n < 12 {
        return "…".into();
    }
    let head: String = key.chars().take(4).collect();
    let tail: String = key.chars().skip(n - 4).collect();
    format!("{head}…{tail}")
}

/// One plain `GET /health`; true only when a Strata server answers (HTTP 200 with `"service":"strata"`). No HTTP
/// client needed.
#[must_use]
pub fn health_ok(host: &str, port: u16) -> bool {
    use std::io::{Read, Write};
    let host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
    let Ok(mut s) = std::net::TcpStream::connect_timeout(
        &std::net::SocketAddr::new(host.parse().unwrap_or([127, 0, 0, 1].into()), port),
        std::time::Duration::from_secs(1),
    ) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
    if s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    // a foreign service on the port can answer 200 too: require the body this server writes, not just the status
    let mut buf = Vec::new();
    let _ = s.take(64 << 10).read_to_end(&mut buf);
    let Some(split) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
        return false;
    };
    let head = &buf[..split];
    if !head.starts_with(b"HTTP/1.1 200") && !head.starts_with(b"HTTP/1.0 200") {
        return false;
    }
    serde_json::from_slice::<serde_json::Value>(&buf[split + 4..])
        .ok()
        .and_then(|v| v["service"].as_str().map(|s| s == "strata"))
        .unwrap_or(false)
}

/// Whether the process `pid` owns a **listening** socket on `port`, according to `/proc/<pid>/fd` and
/// `/proc/net/tcp{,6}`. `launch` uses this after spawning the server: a foreign process can bind the port while the
/// model loads and answer `/health` with `{"service":"strata"}`, and the health probe alone cannot tell it from the
/// child.
///
/// Returns `true` when `/proc` cannot be inspected (a non-Linux host): there is nothing better to check there, and the
/// old health-only behaviour is kept rather than blocking every launch.
#[must_use]
pub fn child_listens_on(pid: u32, port: u16) -> bool {
    let Ok(entries) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
        return true;
    };
    let mut sockets = std::collections::HashSet::new();
    for entry in entries.flatten() {
        let Ok(target) = std::fs::read_link(entry.path()) else {
            continue;
        };
        let Some(rest) = target.to_str().and_then(|t| t.strip_prefix("socket:[")) else {
            continue;
        };
        let Some(inode) = rest.strip_suffix(']').and_then(|i| i.parse::<u64>().ok()) else {
            continue;
        };
        sockets.insert(inode);
    }
    if sockets.is_empty() {
        return false;
    }
    for path in ["/proc/net/tcp", "/proc/net/tcp6"] {
        if let Ok(text) = std::fs::read_to_string(path)
            && proc_net_listening(&text, port).any(|inode| sockets.contains(&inode))
        {
            return true;
        }
    }
    false
}

/// The inodes of the LISTEN sockets on `port` in one `/proc/net/tcp`-format table.
fn proc_net_listening(text: &str, port: u16) -> impl Iterator<Item = u64> + '_ {
    text.lines().skip(1).filter_map(move |line| {
        let fields: Vec<&str> = line.split_whitespace().collect();
        // sl local_address rem_address st tx:rx tr:tm retrnsmt uid timeout inode
        if fields.len() < 10 || fields[3] != "0A" {
            return None;
        }
        let (_, local_port) = fields[1].rsplit_once(':')?;
        if u16::from_str_radix(local_port, 16).ok()? != port {
            return None;
        }
        fields[9].parse().ok()
    })
}

/// The directory for run state: `$XDG_RUNTIME_DIR/strata`, else `~/.local/state/strata`.
#[must_use]
pub fn default_state_dir(env: &dyn Fn(&str) -> Option<String>) -> PathBuf {
    if let Some(d) = env("XDG_RUNTIME_DIR").filter(|s| !s.is_empty()) {
        return PathBuf::from(d).join("strata");
    }
    let home = env("HOME").unwrap_or_else(|| "/tmp".into());
    PathBuf::from(home).join(".local/state/strata")
}

#[cfg(test)]
mod tests {
    use super::{health_ok, proc_net_listening};

    /// One fake HTTP response per connection, on a thread that exits after the first accept.
    fn once(body: &'static str) -> u16 {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            if let Ok((mut s, _)) = l.accept() {
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        port
    }

    #[test]
    fn a_plain_200_is_not_a_strata_health_answer() {
        // a foreign service on the port used to satisfy the readiness probe
        assert!(!health_ok("127.0.0.1", once(r#"{"ok":true}"#)));
        assert!(!health_ok(
            "127.0.0.1",
            once(r#"{"status":"ok","service":"other"}"#)
        ));
        assert!(health_ok(
            "127.0.0.1",
            once(r#"{"status":"ok","service":"strata","model":"m"}"#)
        ));
    }
    #[test]
    fn proc_net_listening_takes_only_listen_sockets_on_the_port() {
        // port 8080 = 0x1F90: one v4 listener, one established connection on it, one listener on 80, one v6 listener
        let text = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n\
 0: 0100007F:1F90 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 111 1\n\
 1: 0100007F:1F90 0100007F:9999 01 00000000:00000000 00:00000000 00000000 1000 0 222 1\n\
 2: 0100007F:0050 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 333 1\n\
 3: 00000000000000000000000001000000:1F90 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 444 1\n";
        let got: Vec<u64> = proc_net_listening(text, 8080).collect();
        assert_eq!(got, vec![111, 444]);
        assert_eq!(proc_net_listening(text, 81).count(), 0);
    }
}
