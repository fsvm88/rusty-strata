//! Read-only header dump: architecture, a few keys, and tensor types per role (developer tool, no tensor data read).
use std::collections::BTreeMap;

fn main() {
    let path = std::env::args().nth(1).expect("path to the first shard");
    let set = strata_gguf::GgufSet::open(std::path::Path::new(&path)).expect("open");
    println!("arch {:?}", set.get_str("general.architecture"));
    let mut by: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for name in set.tensor_names() {
        let t = set.tensor_info(name).expect("info");
        let role = match name.strip_prefix("blk.") {
            Some(rest) => format!("blk.N.{}", rest.split_once('.').map_or("", |x| x.1)),
            None => name.to_owned(),
        };
        let e = by
            .entry(format!("{role} {:?} {:?}", t.ty, t.dims))
            .or_default();
        e.0 += 1;
        e.1 += t.n_bytes().unwrap_or(0);
    }
    for (k, (n, b)) in &by {
        println!("{n:4}x {b:>14} {k}");
    }
}
