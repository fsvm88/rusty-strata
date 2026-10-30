//! Prints selected metadata keys (developer tool).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let set = strata_gguf::GgufSet::open(std::path::Path::new(&a[1])).expect("open");
    for k in &a[2..] {
        println!("{k} = {:?}", set.get(k));
    }
}
