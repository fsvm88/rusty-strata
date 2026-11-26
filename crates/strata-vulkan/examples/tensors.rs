//! Lists a GGUF's tensors (name, type, dims) for the layers given, to plan the Vulkan loader: `tensors <file> [layer ...]`.
#![allow(missing_docs, clippy::print_stdout, clippy::expect_used)]
use strata_gguf::GgufSet;

fn main() {
    let mut a = std::env::args().skip(1);
    let path = a.next().expect("a file");
    let layers: Vec<String> = a.map(|l| format!("blk.{l}.")).collect();
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let mut names: Vec<&str> = set.tensor_names().collect();
    names.sort_unstable();
    for n in names {
        if n.starts_with("blk.") && !layers.iter().any(|l| n.starts_with(l.as_str())) {
            continue;
        }
        let i = set.tensor_info(n).expect("info");
        println!("{n:44} {:?} {:?}", i.ty, i.dims);
    }
}
