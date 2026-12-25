//! The card's memory in the tests of what a backend takes and leaves free: the kernel driver's counters (amdgpu), and a
//! second process that holds some of it.

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub const MIB: u64 = 1 << 20;

fn number(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The free memory of the largest amdgpu card by the kernel's counters: every process counts.
pub fn sysfs_free() -> Option<u64> {
    let cards = std::fs::read_dir("/sys/class/drm").ok()?.flatten();
    cards
        .filter_map(|c| {
            let dir = c.path().join("device");
            let total = number(&dir.join("mem_info_vram_total"))?;
            Some((total, total - number(&dir.join("mem_info_vram_used"))?))
        })
        .max()
        .map(|(_, free)| free)
}

/// What this process holds of the card through HIP, which goes through the compute driver (KFD).
pub fn own_hip() -> Option<u64> {
    hip_of(std::process::id())
}

fn hip_of(pid: u32) -> Option<u64> {
    std::fs::read_dir(format!("/sys/class/kfd/kfd/proc/{pid}"))
        .ok()?
        .flatten()
        .filter(|f| f.file_name().to_string_lossy().starts_with("vram_"))
        .map(|f| number(&f.path()))
        .sum()
}

/// What this process holds of the card through the graphics driver (Vulkan), by its DRM clients.
pub fn own_drm() -> Option<u64> {
    drm_of(std::process::id())
}

fn drm_of(pid: u32) -> Option<u64> {
    let mut clients = std::collections::BTreeMap::new();
    for f in std::fs::read_dir(format!("/proc/{pid}/fdinfo"))
        .ok()?
        .flatten()
    {
        let text = std::fs::read_to_string(f.path()).unwrap_or_default();
        let field = |key: &str| {
            let line = text.lines().find_map(|l| l.strip_prefix(key))?;
            line.split_whitespace().next()?.parse::<u64>().ok()
        };
        if let (Some(id), Some(kib)) = (field("drm-client-id:"), field("drm-total-vram:")) {
            clients.insert(id, kib << 10);
        }
    }
    (!clients.is_empty()).then(|| clients.values().sum())
}

/// Who holds the card now, for the message of a failed check: the kernel's free memory, and what each process holds that this
/// user may look at.
pub fn holders() -> String {
    let mib = |b: Option<u64>| b.map_or("-".to_owned(), |b| (b / MIB).to_string());
    let mut out = format!("sysfs: {} MiB free; held in MiB:", mib(sysfs_free()));
    let processes = std::fs::read_dir("/proc").into_iter().flatten().flatten();
    for pid in processes.filter_map(|p| p.file_name().to_str()?.parse::<u32>().ok()) {
        let (hip, drm) = (hip_of(pid), drm_of(pid));
        if hip.is_none() && drm.is_none() {
            continue;
        }
        let name = std::fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
        let (hip, drm) = (mib(hip), mib(drm));
        out += &format!(" {} [{pid}] HIP {hip} graphics {drm};", name.trim());
    }
    out
}

const ASKED: &str = "STRATA_TEST_HOLD_BYTES";
const HOLDING: &str = "holding the memory";

/// The body of the test that [`Holder::start`] runs in another process: it holds what `alloc` gives until its input ends, so
/// also when the process that started it is gone. Run on its own that test does nothing.
pub fn hold_when_asked<T>(alloc: impl FnOnce(u64) -> T) {
    let Some(bytes) = std::env::var(ASKED).ok().and_then(|v| v.parse().ok()) else {
        return;
    };
    let held = alloc(bytes);
    println!("{HOLDING}");
    let _ = std::io::stdin().read_to_end(&mut Vec::new());
    drop(held);
}

/// Another process that holds memory of the card until this is dropped.
pub struct Holder {
    child: Child,
    stdin: Option<ChildStdin>,
    out: BufReader<ChildStdout>,
}

impl Holder {
    /// Runs the test `name` (its whole path) of this test binary, which calls [`hold_when_asked`], for `bytes`.
    pub fn start(name: &str, bytes: u64) -> Self {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(ASKED, bytes.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let holds = out
            .by_ref()
            .lines()
            .map_while(Result::ok)
            .any(|l| l.contains(HOLDING));
        let holder = Self { child, stdin, out };
        assert!(holds, "{name} did not take {bytes} bytes; {}", holders());
        holder
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }
}

impl Drop for Holder {
    fn drop(&mut self) {
        drop(self.stdin.take());
        // its last lines need a reader
        let _ = self.out.read_to_end(&mut Vec::new());
        let _ = self.child.wait();
    }
}

/// Waits until `free` gives at least `bytes`: the driver gives freed memory back a little later.
pub fn wait_for_free(free: impl Fn() -> u64, bytes: u64) {
    let start = std::time::Instant::now();
    while free() < bytes {
        assert!(
            start.elapsed().as_secs() < 10,
            "{} MiB free, {} expected; {}",
            free() / MIB,
            bytes / MIB,
            holders()
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// `n` matrices `m0`, `m1`, ... of `rows` x `cols` in `Q8_0`, all zero, as a file; and their list.
pub fn q8_matrices(n: usize, rows: usize, cols: usize) -> (Vec<u8>, Vec<(String, usize, usize)>) {
    let list: Vec<_> = (0..n).map(|i| (format!("m{i}"), rows, cols)).collect();
    let tensors: Vec<_> = list
        .iter()
        .map(|(name, ..)| strata_gguf::writer::TensorSpec {
            name: name.clone(),
            dims: vec![cols as u64, rows as u64],
            ty: strata_gguf::GgmlType::Q8_0,
            data: vec![0; rows * cols / 32 * 34],
        })
        .collect();
    (strata_gguf::writer::write_gguf(&[], &tensors, 32), list)
}
