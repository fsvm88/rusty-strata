//! S27-R018: the free memory the HIP offload sizes itself from is the card's, whoever holds the rest, and a load takes no more
//! of it than it says.
#![allow(missing_docs)]

use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::offload::HipOffload;
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::require;
use strata_testkit::vram::{
    Holder, MIB, hold_when_asked, holders, own_hip, q8_matrices, sysfs_free, wait_for_free,
};

/// What the desktop may take or give back while a test runs, and what the device takes besides the buffers.
const DRIFT: u64 = 64 * MIB;

fn free(hip: &Hip) -> u64 {
    hip.free_bytes_now().unwrap() as u64
}

#[test]
fn hold_memory_for_another_process() {
    hold_when_asked(|bytes| {
        let hip = Hip::open().unwrap();
        let buffer = hip.alloc(usize::try_from(bytes).unwrap()).unwrap();
        (buffer, hip)
    });
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("", &["hip"]);
}

// covers S27-R018: memory held by another process counts, also when this one holds some too
#[test]
fn the_free_memory_follows_what_another_process_holds() {
    let Ok(hip) = Hip::open() else {
        require::missing("hip", "no HIP device");
        return;
    };
    // 2.5 GiB are taken in all, and 1.5 GiB stay for the desktop
    let before = free(&hip);
    if before < 4096 * MIB + DRIFT {
        eprintln!("SKIP: only {} MiB free", before / MIB);
        return;
    }
    for own in [0, 512 * MIB] {
        wait_for_free(|| free(&hip), before - DRIFT);
        let mine = (own > 0).then(|| hip.alloc(own as usize).unwrap());
        let start = free(&hip);
        assert!(start.abs_diff(before - own) <= DRIFT, "{start} of {before}");
        let other = Holder::start("hold_memory_for_another_process", 2048 * MIB);
        let held = free(&hip);
        let sysfs = sysfs_free();
        // what a failed check of the card's memory prints names the other process and what it holds
        let who = format!("[{}] HIP ", other.pid());
        let text = holders();
        let named = text.split_once(&who).and_then(|(_, t)| {
            let mib = t.split_whitespace().next()?;
            mib.parse::<u64>().ok()
        });
        assert!(named.is_some_and(|m| m >= 2048), "{who}: {text}");
        drop(other);
        drop(mine);
        eprintln!(
            "own {}: {} MiB free, {} with another process, sysfs {:?}",
            own / MIB,
            start / MIB,
            held / MIB,
            sysfs.map(|f| f / MIB)
        );
        // a process with an open HIP device holds about 200 MiB besides its buffers
        let took = start.saturating_sub(held);
        let seen = 2048 * MIB..=2304 * MIB + DRIFT;
        assert!(seen.contains(&(took + DRIFT)), "{took} seen");
        assert!(sysfs.is_none_or(|s| s.abs_diff(held) <= DRIFT));
    }
}

/// Loads `tensors` and gives what the process then holds more than before, and what the offload says it takes.
fn load(set: &GgufSet, tensors: &[(String, usize, usize)]) -> (u64, u64) {
    let hip = Hip::open().unwrap();
    let before = own_hip().unwrap();
    let off = HipOffload::load_tensors(hip, set, tensors, u64::MAX).unwrap();
    (own_hip().unwrap() - before, off.bytes())
}

// covers S27-R018: the driver rounds an allocation up, which counts: the reserve and `device.vram_budget_mib` rest on this number
#[test]
fn a_load_takes_no_more_of_the_card_than_it_says() {
    if Hip::open().is_err() {
        require::missing("hip", "no HIP device");
        return;
    }
    if own_hip().is_none() {
        eprintln!("SKIP: no counter of this process's memory");
        return;
    }
    // a little over 2 MiB each: the driver gives out 4
    let (bytes, list) = q8_matrices(100, 1984, 1024);
    with_bytes(&bytes, |set| {
        let (took, says) = load(set, &list);
        eprintln!("{} MiB taken, {} said", took / MIB, says / MIB);
        assert!(took <= says, "{took} bytes taken, {says} said");
        // and it is not refused on a card that has room for it
        assert!(says <= took + 2 * DRIFT, "{took} bytes taken, {says} said");
        let budget = |b| HipOffload::load_tensors(Hip::open().unwrap(), set, &list, b);
        assert!(budget(says).is_ok());
        assert!(budget(says - 1).is_err());
    });
}

/// `layers` layers of `per_layer` matrices of `copies` times 1984 x 1024, all zero, as `Q8_0`.
fn layered(layers: usize, per_layer: usize, copies: usize) -> Vec<u8> {
    let (rows, cols) = (1984, 1024);
    let mut dims = vec![cols as u64, rows as u64];
    if copies > 1 {
        dims.push(copies as u64);
    }
    let tensors: Vec<_> = (0..layers * per_layer)
        .map(|i| strata_gguf::writer::TensorSpec {
            name: format!("blk.{}.m{}.weight", i / per_layer, i % per_layer),
            dims: dims.clone(),
            ty: strata_gguf::GgmlType::Q8_0,
            data: vec![0; copies * rows * cols / 32 * 34],
        })
        .collect();
    strata_gguf::writer::write_gguf(&[], &tensors, 32)
}

// covers S27-R018, S24-R008: the load of `deepseek4` and `deepseek41`, which takes the leading layers that fit
#[test]
fn a_load_of_leading_layers_takes_no_more_of_the_card_than_it_says() {
    if Hip::open().is_err() {
        require::missing("hip", "no HIP device");
        return;
    }
    if own_hip().is_none() {
        eprintln!("SKIP: no counter of this process's memory");
        return;
    }
    // one matrix takes 4 MiB for a little over 2, a stack of three 8 for a little over 6
    for (layers, per_layer, copies) in [(25, 4, 1), (20, 2, 3)] {
        with_bytes(&layered(layers, per_layer, copies), |set| {
            let load = |budget| {
                let hip = Hip::open().unwrap();
                HipOffload::load(hip, set, budget, layers, &|_| None)
            };
            let before = {
                let _hip = Hip::open().unwrap();
                own_hip().unwrap()
            };
            let all = load(u64::MAX).unwrap();
            let (took, says) = (own_hip().unwrap() - before, all.bytes());
            assert_eq!(all.layers(), layers);
            drop(all);
            eprintln!("{} MiB taken, {} said", took / MIB, says / MIB);
            assert!(took <= says, "{took} bytes taken, {says} said");
            assert!(says <= took + 2 * DRIFT, "{took} bytes taken, {says} said");
            // what it says is also what it asks for: a byte less is a layer less, down to the first one
            assert_eq!(load(says).unwrap().layers(), layers);
            let fewer = load(says - 1).unwrap();
            assert_eq!(fewer.layers(), layers - 1);
            let one = says - (says - fewer.bytes()) * (layers as u64 - 1);
            drop(fewer);
            assert_eq!(load(one).unwrap().layers(), 1);
            assert!(load(one - 1).is_err());
        });
    }
}

/// The steps of a load of the file at `STRATA_REAL_NEMOCHONK`: run by hand.
// covers S27-R018
#[test]
#[ignore = "needs the real file (STRATA_REAL_NEMOCHONK)"]
fn the_real_file_takes_no_more_of_the_card_than_the_load_says() {
    let set = GgufSet::open(std::env::var("STRATA_REAL_NEMOCHONK").unwrap().as_ref()).unwrap();
    let list: Vec<_> = strata_engine::nemochonk::dense_tensors(&set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let sizes: Vec<u64> = list
        .iter()
        .map(|(_, r, c)| (r * c / 32 * 34) as u64)
        .collect();
    let rounded: u64 = sizes.iter().map(|b| b.next_multiple_of(2 * MIB)).sum();
    let mib = |b: u64| b as f64 / MIB as f64;
    let start = sysfs_free().unwrap();
    let hip = Hip::open().unwrap();
    let (open, own) = (free(&hip), own_hip().unwrap());
    eprintln!(
        "{:.1} MiB free before the open, {:.1} by the device's info, {:.1} after it; the runtime holds {:.1}",
        mib(start),
        mib(hip.info().free_bytes as u64),
        mib(open),
        mib(own)
    );
    let off = HipOffload::load_tensors(hip, &set, &list, u64::MAX).unwrap();
    let took = own_hip().unwrap() - own;
    eprintln!(
        "{} matrices, {:.1} MiB, {:.1} in steps of 2 MiB; {:.1} MiB free at the open and {:.1} after the load; {:.1} MiB taken, \
         {:.1} said",
        list.len(),
        mib(sizes.iter().sum()),
        mib(rounded),
        mib(open),
        mib(free(off.hip())),
        mib(took),
        mib(off.bytes())
    );
    assert!(took <= off.bytes());
}
