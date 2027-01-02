//! S27-R019: the free memory the Vulkan offload sizes itself from is the card's, whoever holds the rest (RADV), and a load takes
//! no more of it than it says.
#![allow(missing_docs)]

use strata_gguf::GgufSet;
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::require;
use strata_testkit::vram::{
    Holder, MIB, hold_when_asked, holders, own_drm, q8_matrices, sysfs_free, wait_for_free,
};
use strata_vulkan::{VkOffload, Vulkan, shader};

/// What the desktop may take or give back while a test runs.
const DRIFT: u64 = 64 * MIB;

#[test]
fn hold_memory_for_another_process() {
    hold_when_asked(|bytes| {
        let vk = Vulkan::new().unwrap();
        (vk.buffer(bytes).unwrap(), vk)
    });
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    require::check_hidden_card("", &["vulkan"]);
}

// covers S27-R019: memory held by another process counts, also when this one holds some too
#[test]
fn the_free_memory_follows_what_another_process_holds() {
    let Some((vk, before)) = Vulkan::new()
        .ok()
        .and_then(|vk| vk.free_bytes_now().map(|f| (vk, f)))
    else {
        require::missing("vulkan", "no Vulkan device or no memory budget");
        return;
    };
    // 2.5 GiB are taken in all, and 1.5 GiB stay for the desktop
    if before < 4096 * MIB + DRIFT {
        eprintln!("SKIP: only {} MiB free", before / MIB);
        return;
    }
    let free = || vk.free_bytes_now().unwrap();
    for own in [0, 512 * MIB] {
        wait_for_free(free, before - DRIFT);
        let mine = (own > 0).then(|| vk.buffer(own).unwrap());
        let start = free();
        assert!(start.abs_diff(before - own) <= DRIFT, "{start} of {before}");
        let other = Holder::start("hold_memory_for_another_process", 2048 * MIB);
        let held = free();
        let sysfs = sysfs_free();
        // what a failed check of the card's memory prints names the other process and what it holds
        let who = format!("[{}] graphics ", other.pid());
        let text = holders();
        let named = text.split_once(&who).and_then(|(_, t)| {
            let mib = t.split(';').next()?;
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
        let took = start.saturating_sub(held);
        assert!(took.abs_diff(2048 * MIB) <= DRIFT, "{took} seen");
        assert!(sysfs.is_none_or(|s| s.abs_diff(held) <= DRIFT));
    }
}

/// Loads `tensors` and gives what the process then holds more than before, and what the offload says it takes.
fn load(set: &GgufSet, tensors: &[(String, usize, usize)]) -> (u64, u64) {
    let vk = Vulkan::new().unwrap();
    let before = own_drm().unwrap();
    let off = VkOffload::load_on(vk, set, tensors, u64::MAX).unwrap();
    (own_drm().unwrap() - before, off.bytes())
}

fn check(n: usize, rows: usize, cols: usize) {
    if Vulkan::new().is_err() || shader("matvec_q8_0_exact").is_none() {
        require::missing("vulkan", "no Vulkan device or no shaders");
        return;
    }
    let (bytes, list) = q8_matrices(n, rows, cols);
    with_bytes(&bytes, |set| {
        let _open = Vulkan::new().unwrap();
        if own_drm().is_none() {
            eprintln!("SKIP: no counter of this process's memory");
            return;
        }
        let (took, says) = load(set, &list);
        eprintln!("{} MiB taken, {} said", took / MIB, says / MIB);
        assert!(took <= says, "{took} bytes taken, {says} said");
        // and it is not refused on a card that has room for it
        assert!(says <= took + 2 * DRIFT, "{took} bytes taken, {says} said");
        assert!(VkOffload::load(set, &list, says).is_ok());
        assert!(VkOffload::load(set, &list, says - 1).is_err());
    });
}

// covers S27-R019: the output buffer holds the eight widest matrices' outputs for a whole prompt chunk
#[test]
fn a_load_counts_the_output_buffer() {
    check(8, 131_072, 32);
}

// covers S27-R019: a command buffer is kept for every matrix, about 96 KiB each on RADV
#[test]
fn a_load_counts_the_command_buffers() {
    check(2000, 64, 32);
}

/// The steps of a load of the file at `STRATA_REAL_NEMOCHONK`: run by hand.
// covers S27-R019
#[test]
#[ignore = "needs the real file (STRATA_REAL_NEMOCHONK)"]
fn the_real_file_takes_no_more_of_the_card_than_the_load_says() {
    let set = GgufSet::open(std::env::var("STRATA_REAL_NEMOCHONK").unwrap().as_ref()).unwrap();
    let list: Vec<_> = strata_engine::nemochonk::dense_tensors(&set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    let weights: u64 = list.iter().map(|(_, r, c)| (r * c / 32 * 36) as u64).sum();
    let mut widest: Vec<u64> = list.iter().map(|(_, r, _)| *r as u64).collect();
    widest.sort_unstable_by(|a, b| b.cmp(a));
    let outputs: u64 = widest.iter().take(8).map(|r| r * 4 * 32).sum();
    // as the server does it: one device to ask, one for the matrices
    let start = own_drm().unwrap_or(0);
    let card = Vulkan::new().unwrap();
    let (free, own) = (card.free_bytes_now().unwrap(), own_drm().unwrap());
    let off = VkOffload::load(&set, &list, u64::MAX).unwrap();
    let took = own_drm().unwrap() - own;
    let mib = |b: u64| b as f64 / MIB as f64;
    eprintln!(
        "{} matrices, {:.1} MiB repacked, output buffer {:.1}; the first device {:.1}; {:.1} MiB free then and {:.1} after the \
         load; {:.1} MiB taken, {:.1} said",
        list.len(),
        mib(weights),
        mib(outputs),
        mib(own - start),
        mib(free),
        mib(card.free_bytes_now().unwrap()),
        mib(took),
        mib(off.bytes())
    );
    assert!(took <= off.bytes());
}

// covers S19-R189: the total is the heap's, so that what other programs hold can be told from it
#[test]
fn the_memory_total_is_the_cards_not_the_budget_left_to_this_process() {
    let Some((_, total)) = Vulkan::new().ok().and_then(|vk| vk.memory_budget_now()) else {
        require::missing("vulkan", "no Vulkan device or no memory budget");
        return;
    };
    let Some(card) = std::fs::read_dir("/sys/class/drm")
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .find_map(|e| {
            std::fs::read_to_string(e.path().join("device/mem_info_vram_total"))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        })
    else {
        eprintln!("SKIP: no kernel figure for the card");
        return;
    };
    assert!(total.abs_diff(card) <= DRIFT, "{total} of {card}");
}
