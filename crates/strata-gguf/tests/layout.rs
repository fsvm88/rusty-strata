//! The block-format table is the one place a type's id, name, values per block and bytes per block are written
//! (S01). Every reader path must agree with it.
#![allow(missing_docs)]

use strata_gguf::{GgmlType, dequantize_row};

// covers S01-R001
#[test]
fn the_table_round_trips_every_id_and_name() {
    for ty in GgmlType::ALL {
        let l = ty.layout();
        assert_eq!(l.ty, ty);
        assert!(l.elems > 0 && l.bytes > 0, "{ty:?}");
        assert_eq!(GgmlType::from_id(l.id).unwrap(), ty, "{ty:?}");
        assert_eq!(ty.id(), l.id);
        assert_eq!(ty.name(), l.name);
        assert_eq!(ty.block_elems(), l.elems as usize);
        assert_eq!(ty.block_bytes(), l.bytes as usize);
        // a block is at least one byte per 8 values for every quantised type (a sanity bound, not a bit rate)
        assert!(l.bytes * 8 >= l.elems, "{ty:?}");
    }
    // every id maps to a type in the table (the reverse direction)
    for id in 0..=200u32 {
        if let Ok(ty) = GgmlType::from_id(id) {
            assert_eq!(ty.layout().id, id);
            assert!(GgmlType::ALL.contains(&ty), "{ty:?} missing from ALL");
        }
    }
}

// covers S01-R001
#[test]
fn a_block_of_every_type_dequantises_to_its_declared_width() {
    for ty in GgmlType::ALL {
        let l = ty.layout();
        let bytes = vec![0u8; l.bytes as usize];
        let mut out = vec![0f32; l.elems as usize];
        dequantize_row(ty, &bytes, &mut out).unwrap_or_else(|e| panic!("{ty:?}: {e}"));
        assert_eq!(out.len(), l.elems as usize, "{ty:?}");
    }
}

/// The WGSL item files (`kq_*` matvec, `gq_*` gather) and the HIP block header hand-write the same block sizes and
/// values per block as the table above. A layout change that reaches only one of the three places reads the wrong
/// scale or the wrong block stride, so every copy is checked here (S01, S11-R013). The kinds are listed explicitly:
/// adding a shader or a header struct means adding it to the table too.
// covers S01-R001
#[test]
fn the_shader_and_hip_copies_of_the_block_table_match_it() {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;

    // (file stem, type) for the shader kinds
    const SHADERS: &[(&str, GgmlType)] = &[
        ("iq1_m", GgmlType::Iq1M),
        ("iq2_s", GgmlType::Iq2S),
        ("iq2_xs", GgmlType::Iq2Xs),
        ("iq2_xxs", GgmlType::Iq2Xxs),
        ("iq3_s", GgmlType::Iq3S),
        ("iq3_xxs", GgmlType::Iq3Xxs),
        ("iq4_nl", GgmlType::Iq4Nl),
        ("iq4_xs", GgmlType::Iq4Xs),
        ("pq2_0", GgmlType::Pq2_0),
        ("ptq1_0", GgmlType::Ptq1_0),
        ("q2_0", GgmlType::Q2_0),
        ("q2_k", GgmlType::Q2K),
        ("q3_k", GgmlType::Q3K),
        ("q4_k", GgmlType::Q4K),
        ("q5_k", GgmlType::Q5K),
        ("q6_k", GgmlType::Q6K),
    ];
    // (header struct, type); Q8_1 is an activation format with no ggml tensor type
    const HIP: &[(&str, Option<GgmlType>)] = &[
        ("Q8_0", Some(GgmlType::Q8_0)),
        ("Q8_1", None),
        ("Q2K", Some(GgmlType::Q2K)),
        ("Q3K", Some(GgmlType::Q3K)),
        ("Q4K", Some(GgmlType::Q4K)),
        ("Q5K", Some(GgmlType::Q5K)),
        ("Q6K", Some(GgmlType::Q6K)),
        ("Q2_0", Some(GgmlType::Q2_0)),
        ("Mxfp4", Some(GgmlType::Mxfp4)),
        ("Q4_0", Some(GgmlType::Q4_0)),
        ("Q4_1", Some(GgmlType::Q4_1)),
        ("Q5_0", Some(GgmlType::Q5_0)),
        ("Q5_1", Some(GgmlType::Q5_1)),
        ("Q8K", None), // the Q8_K activation block, like Q8_1
        ("Iq2Xxs", Some(GgmlType::Iq2Xxs)),
        ("Iq2Xs", Some(GgmlType::Iq2Xs)),
        ("Iq2S", Some(GgmlType::Iq2S)),
        ("Iq3Xxs", Some(GgmlType::Iq3Xxs)),
        ("Iq3S", Some(GgmlType::Iq3S)),
        ("Iq1S", Some(GgmlType::Iq1S)),
        ("Iq1M", Some(GgmlType::Iq1M)),
        ("Iq4Nl", Some(GgmlType::Iq4Nl)),
        ("Iq4Xs", Some(GgmlType::Iq4Xs)),
    ];

    /// `const NAME: u32 = <digits>u;`
    fn wgsl_const(text: &str, name: &str) -> Option<u32> {
        let pat = format!("const {name}: u32 = ");
        let rest = text.split_once(&pat)?.1;
        rest[..rest.find('u')?].parse().ok()
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let shader_dir = root.join("crates/strata-gpu/src/shaders");

    // every kq_*/gq_* file is in the table, and its constants are the table's
    let mut seen_k = Vec::new();
    let mut seen_g = Vec::new();
    let mut entries: Vec<_> = fs::read_dir(&shader_dir)
        .expect("read the shader directory")
        .map(|e| e.expect("directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        let Some(file) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(stem) = file.strip_suffix(".wgsl").and_then(|s| {
            s.strip_prefix("kq_")
                .map(|s| (s, "kq"))
                .or_else(|| s.strip_prefix("gq_").map(|s| (s, "gq")))
        }) else {
            continue;
        };
        let (stem, prefix) = stem;
        if stem == "pq2x" && prefix == "kq" {
            // the device form of the 2-bit Bonsai packings (`kquant::device_form`): a 36-byte block of 128 values, not a file type
            let text = fs::read_to_string(&path).expect("read a shader");
            assert_eq!(
                wgsl_const(&text, "BLOCK_BYTES"),
                Some(36),
                "{file}: the device form is 36 bytes"
            );
            continue;
        }
        let ty = SHADERS
            .iter()
            .find(|(s, _)| *s == stem)
            .map(|(_, t)| *t)
            .unwrap_or_else(|| panic!("{file} has no row in the block-layout test table"));
        let text = fs::read_to_string(&path).expect("read a shader");
        let bytes = wgsl_const(&text, "BLOCK_BYTES")
            .unwrap_or_else(|| panic!("{file} declares no BLOCK_BYTES"));
        // the device models two PQ2_0 blocks as one (the unit of the Q8_K activation the CPU reads for it)
        let per_device_block = if stem == "pq2_0" { 2 } else { 1 };
        assert_eq!(
            bytes as usize,
            per_device_block * ty.block_bytes(),
            "{file}: BLOCK_BYTES disagrees with GgmlType::layout"
        );
        if prefix == "gq" {
            let values = wgsl_const(&text, "BLOCK_VALUES")
                .unwrap_or_else(|| panic!("{file} declares no BLOCK_VALUES"));
            assert_eq!(
                values as usize,
                ty.block_elems(),
                "{file}: BLOCK_VALUES disagrees with GgmlType::layout"
            );
            seen_g.push(stem.to_owned());
        } else {
            seen_k.push(stem.to_owned());
        }
    }
    seen_k.sort_unstable();
    seen_g.sort_unstable();
    let mut want_k: Vec<_> = SHADERS.iter().map(|(s, _)| (*s).to_owned()).collect();
    want_k.sort_unstable();
    assert_eq!(
        seen_k, want_k,
        "the matvec item files are not the table's kinds"
    );
    // the gather path has no Q4_K/Q5_K/Q6_K item (the K kinds gather through the quantiser)
    let want_g: Vec<_> = want_k
        .iter()
        // the Ternary Bonsai kinds have no device gather (the hybrid engine reads the embedding rows on the CPU)
        .filter(|s| *s != "pq2_0" && *s != "ptq1_0")
        .filter(|s| !s.ends_with("_k") || *s == "q2_k" || *s == "q3_k")
        .cloned()
        .collect();
    assert_eq!(
        seen_g, want_g,
        "the gather item files are not the expected kinds"
    );

    // the HIP header's struct table
    let header = fs::read_to_string(
        root.join("crates/strata-hip/hip/include/strata/kernels/block_layout.h"),
    )
    .expect("read the HIP block-layout header");
    let mut hip: BTreeMap<String, usize> = BTreeMap::new();
    let mut rest = header.as_str();
    while let Some(i) = rest.find("struct ") {
        rest = &rest[i + 7..];
        let Some(brace) = rest.find(" {") else { break };
        let name = &rest[..brace];
        if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        let body_start = brace + 2;
        let Some(end) = rest[body_start..].find("};") else {
            panic!("unterminated struct {name}");
        };
        let body = &rest[body_start..body_start + end];
        if let Some(b) = body.split_once("bytes = ") {
            let n: usize = b.1[..b.1.find(';').expect("bytes value")]
                .trim()
                .parse()
                .expect("a byte count");
            assert!(
                hip.insert(name.to_owned(), n).is_none(),
                "duplicate struct {name}"
            );
        }
        rest = &rest[body_start + end + 2..];
    }
    assert_eq!(
        hip.len(),
        HIP.len(),
        "the header struct table has an unexpected size"
    );
    for (name, ty) in HIP {
        let got = *hip
            .get(*name)
            .unwrap_or_else(|| panic!("the header has no struct {name}"));
        if let Some(ty) = ty {
            assert_eq!(
                got,
                ty.block_bytes(),
                "{name}: bytes disagree with GgmlType::layout"
            );
        }
    }
    // the two activation blocks are not ggml tensor types, so their sizes are pinned here
    assert_eq!(hip["Q8_1"], 36, "q8_1 activation block");
    assert_eq!(hip["Q8K"], 292, "q8_K activation block");
}
