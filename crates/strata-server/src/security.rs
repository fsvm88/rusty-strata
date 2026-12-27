//! Host / Origin / CORS protection of a keyless server (spec S12h): a web page must not be able to drive a local model
//! server, neither by DNS rebinding nor by cross-site requests.

use std::collections::HashSet;
use std::net::IpAddr;

/// `Example.com:8080` -> `example.com`, `[::1]:8095` -> `::1`; `""` when malformed (spec S12h-R001).
#[must_use]
pub fn host_name(value: &str) -> String {
    let v = value.trim().to_lowercase();
    if let Some(rest) = v.strip_prefix('[') {
        return match rest.split_once(']') {
            Some((name, after))
                if after.is_empty()
                    || (after.starts_with(':')
                        && after.len() > 1
                        && after[1..].chars().all(|c| c.is_ascii_digit())) =>
            {
                name.to_owned()
            }
            _ => String::new(),
        };
    }
    let mut name = v.as_str();
    match v.matches(':').count() {
        0 => {}
        1 => {
            let Some((h, port)) = v.split_once(':') else {
                return String::new();
            };
            if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                return String::new();
            }
            name = h;
        }
        _ => return v, // a bare IPv6 address (a config entry)
    }
    let name = name.trim_end_matches('.');
    if !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '-' | '.' | '_'))
    {
        name.to_owned()
    } else {
        String::new()
    }
}

fn name_in(name: &str, names: &HashSet<String>) -> bool {
    names.contains(name)
        || names
            .iter()
            .any(|n| n.starts_with('.') && (name.ends_with(n.as_str()) || name == &n[1..]))
}

/// The config's `allowed_hosts` plus a comma-separated environment value (spec S12h-R002).
///
/// # Errors
/// A message naming the bad entry.
pub fn allowed_hosts_of(items: &[String], env: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for raw in items
        .iter()
        .map(String::as_str)
        .chain(env.split(',').filter(|x| !x.trim().is_empty()))
    {
        let x = raw.trim().to_lowercase();
        let entry = if x == "*" {
            x
        } else {
            let x = x
                .rsplit("://")
                .next()
                .unwrap_or("")
                .split('/')
                .next()
                .unwrap_or("")
                .to_owned();
            let (dot, bare) = x
                .strip_prefix('.')
                .map_or((false, x.as_str()), |r| (true, r));
            let name = host_name(bare);
            if name.is_empty() {
                return Err(format!(
                    "allowed_hosts: {raw:?} is not a host name like strata.example.com"
                ));
            }
            if dot { format!(".{name}") } else { name }
        };
        if !out.contains(&entry) {
            out.push(entry);
        }
    }
    Ok(out)
}

/// Every name (besides IP addresses) the server answers to (spec S12h-R003). `pc_name` and `lan` are the machine's
/// own name and LAN addresses (injected so tests do not depend on the host).
#[must_use]
pub fn host_names_for(
    bind_host: &str,
    allowed_hosts: &[String],
    trusted_origins: &[String],
    pc_name: Option<&str>,
    lan: &[String],
) -> HashSet<String> {
    let loopback = ["localhost", "127.0.0.1", "::1"];
    let mut names: HashSet<String> = loopback.iter().map(|s| (*s).to_owned()).collect();
    let bind = host_name(bind_host);
    if !bind.is_empty() && bind != "0.0.0.0" && bind != "::" {
        names.insert(bind.clone());
    }
    if !loopback.contains(&bind.as_str()) {
        if let Some(pc) = pc_name {
            let pc = pc.to_lowercase();
            names.insert(format!("{pc}.local"));
            names.insert(pc);
        }
        names.insert("host.docker.internal".into());
        names.extend(lan.iter().cloned());
    }
    names.extend(allowed_hosts.iter().filter(|x| x.as_str() != "*").cloned());
    names.extend(
        trusted_origins
            .iter()
            .map(|o| host_name(trim_origin(o).rsplit("://").next().unwrap_or("")))
            .filter(|n| !n.is_empty()),
    );
    names
}

/// DNS-rebinding check on the Host header (spec S12h-R004).
#[must_use]
pub fn host_allowed(host: Option<&str>, names: &HashSet<String>, any_host: bool) -> bool {
    let Some(h) = host.filter(|h| !h.trim().is_empty()) else {
        return true;
    };
    if any_host {
        return true;
    }
    let name = host_name(h);
    !name.is_empty()
        && (name.parse::<IpAddr>().is_ok()
            || name == "localhost"
            || name.ends_with(".localhost")
            || name_in(&name, names))
}

/// An origin as it is compared: without blanks around it and without a trailing `/`.
fn trim_origin(origin: &str) -> &str {
    origin.trim().trim_end_matches('/')
}

/// Whether `origin` is one of `list`, however either is written (S12h-R005, S12g-R020). `*` is no origin: what it means is up
/// to the list.
#[must_use]
pub fn origin_listed(origin: &str, list: &[String]) -> bool {
    let origin = trim_origin(origin);
    list.iter().any(|o| trim_origin(o) == origin)
}

/// Whether a browser page's `Origin` may use a keyless server (spec S12h-R005).
#[must_use]
pub fn origin_allowed(
    origin: &str,
    host: Option<&str>,
    names: &HashSet<String>,
    origins: &[String],
) -> bool {
    if origin_listed(origin, origins) || origins.iter().any(|o| o == "*") {
        return true;
    }
    let origin = trim_origin(origin);
    let lower = origin.to_lowercase();
    let Some((scheme, rest)) = lower.split_once("://") else {
        return false;
    };
    if scheme.is_empty() {
        return false;
    }
    if scheme != "http" && scheme != "https" {
        return true;
    }
    if host.is_some_and(|h| !h.trim().is_empty() && rest == h.trim().to_lowercase()) {
        return true;
    }
    let name = host_name(rest);
    !name.is_empty()
        && (["localhost", "127.0.0.1", "::1"].contains(&name.as_str())
            || name.ends_with(".localhost")
            || name_in(&name, names))
}

/// The own-page rule of the MCP opt-in (spec S12g-R020): no `Origin` (an empty value counts as absent, as upstream
/// reads it), an origin whose `scheme://host[:port]` suffix is the request's `Host`, or an origin listed in
/// `trusted_origins`. Unlike [`origin_allowed`], loopback names and `cors_origins` open nothing.
#[must_use]
pub fn own_page_origin(origin: Option<&str>, host: Option<&str>, trusted: &[String]) -> bool {
    let Some(origin) = origin.map(trim_origin).filter(|o| !o.is_empty()) else {
        return true;
    };
    if origin_listed(origin, trusted) {
        return true;
    }
    let Some((_, rest)) = origin.split_once("://") else {
        return false;
    };
    host.is_some_and(|h| !h.trim().is_empty() && rest.eq_ignore_ascii_case(h.trim()))
}
