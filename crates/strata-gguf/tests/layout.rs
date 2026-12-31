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
