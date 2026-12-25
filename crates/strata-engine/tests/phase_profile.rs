//! S27-R014: `STRATA_PHASE_PROFILE`. It is read once a process, so every case is a process of its own.
#![allow(missing_docs)]

use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::NemoChonk;
use strata_testkit::moe_engine::with_bytes;
use strata_testkit::tiny_nemochonk_with;

const CHILD: &str = "STRATA_TEST_PHASE_CHILD";
const PROFILE: &str = "STRATA_PHASE_PROFILE";
const LINE: &str = "phase profile per token:";
const PHASES: [&str; 7] = [
    "token",
    "experts",
    "device",
    "gdp",
    "attention",
    "streams",
    "head",
];

/// Not a check of its own: a prompt of 40 tokens and as many single ones as [`CHILD`] says, by its logits.
#[test]
fn phase_child() {
    let Ok(single) = std::env::var(CHILD) else {
        return;
    };
    let single: u32 = single.parse().unwrap();
    with_bytes(&tiny_nemochonk_with(3, &[]), |set| {
        let m = NemoChonk::load(set).unwrap();
        let mut st = m.new_state_with(KvFormat::F32);
        let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 30).collect();
        let mut logits = m.forward_batch(&mut st, &prompt).unwrap();
        for i in 0..single {
            logits.extend(m.forward(&mut st, i % 30).unwrap());
        }
        // FNV-1a
        let hash = logits.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
        });
        println!("\nCHILD {hash:016x} END");
    });
}

/// The report lines and the hash of the logits of a process with `value` in the variable.
fn child(single: u32, value: Option<&str>) -> (Vec<String>, String) {
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "phase_child", "--nocapture"])
        .env(CHILD, single.to_string())
        .env_remove(PROFILE);
    if let Some(v) = value {
        cmd.env(PROFILE, v);
    }
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let hash = stdout.split_once("CHILD ").and_then(|(_, t)| t.get(..16));
    let lines = stderr.lines().filter_map(|l| l.split_once(LINE));
    (
        lines.map(|(_, l)| l.to_owned()).collect(),
        hash.expect("a hash").to_owned(),
    )
}

// covers S27-R014
#[test]
fn the_phase_profile_reports_every_64_tokens_and_changes_nothing_else() {
    let (none, want) = child(88, None);
    assert_eq!(none.len(), 0, "off by default");
    assert_eq!(child(88, Some("0")), (vec![], want.clone()), "off with 0");
    // 40 tokens of a prompt count as 40
    for (single, reports) in [(23, 0), (24, 1), (87, 1), (88, 2)] {
        let (lines, hash) = child(single, Some("1"));
        assert_eq!(lines.len(), reports, "{} tokens: {lines:?}", 40 + single);
        if single == 88 {
            assert_eq!(hash, want, "the logits with the profile on");
        }
        for line in lines {
            // ` token 1.5ms/64 experts 0.4ms/2 ...`
            let words: Vec<_> = line.split_whitespace().collect();
            let names: Vec<_> = words.iter().step_by(2).copied().collect();
            assert_eq!(names, PHASES, "{line}");
            let times: Vec<(f64, f64)> = words
                .iter()
                .skip(1)
                .step_by(2)
                .map(|w| {
                    let (ms, hits) = w.split_once("ms/").expect("a time and a count");
                    (ms.parse().expect("a time"), hits.parse().expect("a count"))
                })
                .collect();
            assert!((times[0].1 - 64.0).abs() < 0.5, "{line}");
            assert!(times.iter().all(|t| t.0 >= 0.0), "{line}");
            // nothing is offloaded here
            assert!(times[2].0.abs() < f64::EPSILON, "{line}");
        }
    }
}
