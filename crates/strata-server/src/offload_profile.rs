#![cfg_attr(not(any(feature = "hip", feature = "vulkan")), allow(dead_code))]
// The option parser is also compiled on CPU-only builds; the device factories use the recorder only with a backend feature.
//! Opt-in warm-profile preparation and route-count saving for the `nemochonk` matvec offload (S27-R027).
//! The wrapper in this module only observes routed jobs and delegates every compute call unchanged.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use strata_engine::expert_plan::{Profile, counts_from_bytes, counts_to_bytes, write_atomic};
use strata_engine::nemochonk;
use strata_engine::offload::{
    ExpertRuns, Experts, Job, MatvecOffload, OffloadStats, StoreMemory, StoreState, Stored,
};
use strata_engine::residency::{ProfileLog, ProfileUpload, profile_uploads};
use strata_gguf::{GgmlType, GgufSet};

/// A profile read from `device.expert_profile`.
#[derive(Clone, Debug)]
pub(crate) struct ProfileFile {
    /// The path named by the option. It is reparsed at preflight and at the actual load.
    pub path: PathBuf,
}

/// The output side of the profile options.
#[derive(Clone, Debug)]
pub(crate) struct SaveProfile {
    /// The STRP path; its STRC sidecar is the same path with `.counts` appended.
    pub path: PathBuf,
    /// Minutes between request-boundary saves, converted to a duration; zero disables periodic saves.
    pub every: Option<Duration>,
}

/// The profile options of one offload factory.
#[derive(Clone, Debug, Default)]
pub(crate) struct ProfileOptions {
    /// A warm start to validate and upload, if requested.
    pub load: Option<ProfileFile>,
    /// A route recorder and its atomic output, if requested.
    pub save: Option<SaveProfile>,
}

impl ProfileOptions {
    /// Whether either profile option needs model metadata or a wrapper.
    pub fn active(&self) -> bool {
        self.load.is_some() || self.save.is_some()
    }

    fn subject(&self) -> (&'static str, &Path) {
        if let Some(load) = &self.load {
            ("device.expert_profile", &load.path)
        } else if let Some(save) = &self.save {
            ("device.expert_profile_save", &save.path)
        } else {
            ("device.expert_profile", Path::new(""))
        }
    }

    fn error(&self, error: impl std::fmt::Display) -> String {
        let (option, path) = self.subject();
        format!("{option} {}: {error}", path.display())
    }
}

/// The validated uploads and optional recorder made before any device allocation.
pub(crate) struct PreparedProfile<'a> {
    /// Ranked stacks to give to the backend; empty when only saving was requested.
    pub uploads: Vec<ProfileUpload<'a>>,
    /// The route recorder to wrap around the backend, when saving was requested.
    pub recorder: Option<RouteRecorder>,
}

/// The sidecar path belonging to a profile path.
fn counts_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".counts");
    PathBuf::from(p)
}

/// Reads an optional STRC sidecar. A missing sidecar means no learned counts; every other failure is named.
fn read_counts(path: &Path, option: &str) -> Result<Option<(u32, u32, Vec<u64>)>, String> {
    let sidecar = counts_path(path);
    let bytes = match std::fs::read(&sidecar) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(format!("{option} {}: {e}", sidecar.display()));
        }
    };
    counts_from_bytes(&bytes)
        .map(Some)
        .map_err(|e| format!("{option} {}: {e}", sidecar.display()))
}

/// Validates model dimensions and builds the upload plan without opening a device.
///
/// The returned stacks borrow `set`; the recorder owns only integer block/address mappings and counts.
pub(crate) fn prepare<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
) -> Result<PreparedProfile<'a>, String> {
    prepare_inner(set, options, None)
}

/// As [`prepare`], also refusing a warm profile whose stacks the named backend cannot execute.
pub(crate) fn prepare_for_backend<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
    supported: &[GgmlType],
) -> Result<PreparedProfile<'a>, String> {
    prepare_inner(set, options, Some(supported))
}

fn prepare_inner<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
    supported: Option<&[GgmlType]>,
) -> Result<PreparedProfile<'a>, String> {
    if !options.active() {
        return Ok(PreparedProfile {
            uploads: Vec::new(),
            recorder: None,
        });
    }
    let (n_layers, n_expert) = nemochonk::profile_dimensions(set).map_err(|e| options.error(e))?;
    if n_layers == 0 {
        return Err(options.error("the loaded model has no run blocks"));
    }
    if n_expert == 0 {
        return Err(options.error("the loaded model has no routed experts"));
    }
    let stacks = nemochonk::expert_stacks(set).map_err(|e| options.error(e))?;
    if options.load.is_some()
        && let Some(supported) = supported
        && let Some((block, up, down)) = stacks
            .iter()
            .find(|(_, up, down)| !supported.contains(&up.ty) || !supported.contains(&down.ty))
    {
        let kinds = supported
            .iter()
            .map(|kind| kind.name())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(options.error(format!(
            "block {block} has {} up and {} down experts; the backend supports {kinds}",
            up.ty.name(),
            down.ty.name()
        )));
    }
    let mut blocks = HashMap::new();
    let mut mapping = Vec::with_capacity(stacks.len());
    for &(block, up, _) in &stacks {
        let stable = u32::try_from(block)
            .map_err(|_| options.error(format!("block {block} does not fit a profile")))?;
        let address = up.data.as_ptr() as usize;
        if blocks.insert(address, stable).is_some() {
            return Err(options.error(format!("stack address {address} is listed twice")));
        }
        mapping.push((block, address));
    }

    // A load sidecar seeds both the warm residency counts and a subsequent save. With save-only,
    // an existing output sidecar lets a restart continue learning instead of starting at zero.
    let loaded = match &options.load {
        Some(load) => read_counts(&load.path, "device.expert_profile")?,
        None => None,
    };
    let seeded = match (&loaded, &options.save) {
        (None, Some(save)) => read_counts(&save.path, "device.expert_profile_save")?,
        _ => None,
    };
    let seed = loaded.clone().or(seeded);
    if let Some((layers, experts, counts)) = &seed
        && (*layers != n_layers
            || *experts != n_expert
            || counts.len() as u64 != u64::from(n_layers) * u64::from(n_expert))
    {
        return Err(options.error(format!(
            "profile counts are {layers} x {experts} with {} entries, but the model is {n_layers} x {n_expert}",
            counts.len()
        )));
    }

    let recorder = options.save.as_ref().map(|save| {
        let counts = seed.map_or_else(
            || vec![0; n_layers as usize * n_expert as usize],
            |(_, _, counts)| counts,
        );
        RouteRecorder::new(n_layers, n_expert, blocks, counts, save.clone())
    });
    let uploads = match &options.load {
        Some(load) => {
            // Do not rely on the selection-time parse: lazy loads may happen after the file changed.
            let bytes = std::fs::read(&load.path)
                .map_err(|e| format!("device.expert_profile {}: {e}", load.path.display()))?;
            let profile = Profile::from_bytes(&bytes)
                .map_err(|e| format!("device.expert_profile {}: {e}", load.path.display()))?;
            if profile.n_layers != n_layers || profile.n_expert != n_expert {
                return Err(format!(
                    "device.expert_profile {}: dimensions are {} x {}, but the loaded model is {n_layers} x {n_expert}",
                    load.path.display(),
                    profile.n_layers,
                    profile.n_expert
                ));
            }
            let log = ProfileLog::new(&mapping, loaded)
                .map_err(|e| format!("device.expert_profile {}: {e}", load.path.display()))?;
            profile_uploads(&log, &profile, &stacks)
                .map_err(|e| format!("device.expert_profile {}: {e}", load.path.display()))?
        }
        None => Vec::new(),
    };
    Ok(PreparedProfile { uploads, recorder })
}

/// The stable route counts and output policy of one loaded model.
pub(crate) struct RouteRecorder {
    n_layers: u32,
    n_expert: u32,
    blocks: HashMap<usize, u32>,
    counts: Mutex<Vec<u64>>,
    save: SaveProfile,
    last_save: Mutex<Instant>,
}

impl RouteRecorder {
    fn new(
        n_layers: u32,
        n_expert: u32,
        blocks: HashMap<usize, u32>,
        counts: Vec<u64>,
        save: SaveProfile,
    ) -> Self {
        Self {
            n_layers,
            n_expert,
            blocks,
            counts: Mutex::new(counts),
            save,
            last_save: Mutex::new(Instant::now()),
        }
    }

    /// Adds every routed use in `job`, including prompt chunks and experts the device did not hold.
    fn record(&self, job: &Experts<'_>) {
        let address = job.up.data.as_ptr() as usize;
        let Some(&block) = self.blocks.get(&address) else {
            // Another model can share the process-wide offload registry; its stacks are not ours.
            return;
        };
        let width = self.n_expert as usize;
        let block = block as usize;
        let mut counts = self.counts.lock().unwrap_or_else(PoisonError::into_inner);
        for &expert in job.ids {
            let Some(at) = block
                .checked_mul(width)
                .and_then(|base| base.checked_add(expert))
            else {
                continue;
            };
            if expert < width
                && let Some(count) = counts.get_mut(at)
            {
                *count = count.saturating_add(1);
            }
        }
    }

    /// Writes the current ranking and its live-count sidecar, each by an atomic rename.
    fn write(&self, why: &str) {
        let (profile, counts) = {
            let counts = self.counts.lock().unwrap_or_else(PoisonError::into_inner);
            if counts.iter().all(|&count| count == 0) {
                return;
            }
            (
                Profile::from_counts(self.n_layers, self.n_expert, 0, &counts).to_bytes(),
                counts_to_bytes(self.n_layers, self.n_expert, &counts),
            )
        };
        let sidecar = counts_path(&self.save.path);
        if let Err(e) = write_atomic(&sidecar, &counts) {
            tracing::warn!(target: "strata::engine", path = %sidecar.display(), why,
                "device.expert_profile_save counts not saved, so the profile is not either: {e}");
            return; // the pair on disk stays one of the same moment
        }
        match write_atomic(&self.save.path, &profile) {
            Ok(()) => {
                tracing::info!(target: "strata::engine", path = %self.save.path.display(), why,
                "expert profile saved")
            }
            Err(e) => {
                tracing::warn!(target: "strata::engine", path = %self.save.path.display(), why,
                "device.expert_profile_save profile not saved: {e}")
            }
        }
    }

    /// Saves at a request boundary when the configured interval has elapsed.
    fn tick(&self) {
        let Some(every) = self.save.every.filter(|duration| !duration.is_zero()) else {
            return;
        };
        {
            let mut last = self
                .last_save
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if last.elapsed() < every {
                return;
            }
            *last = Instant::now();
        }
        self.write("periodic");
    }
}

/// A delegating offload that observes routes and saves them when the last reference goes away.
struct ProfileOffload {
    inner: Arc<dyn MatvecOffload>,
    recorder: RouteRecorder,
}

impl Drop for ProfileOffload {
    fn drop(&mut self) {
        self.recorder.write("drop");
    }
}

impl MatvecOffload for ProfileOffload {
    fn store_state(&self) -> StoreState {
        self.inner.store_state()
    }

    fn store_memory(&self) -> Option<StoreMemory> {
        self.inner.store_memory()
    }

    fn store_failures(&self) -> u32 {
        self.inner.store_failures()
    }

    fn card_free(&self) -> Option<u64> {
        self.inner.card_free()
    }

    fn drop_store(&self) -> bool {
        self.inner.drop_store()
    }

    fn rebuild_store(&self) -> bool {
        self.inner.rebuild_store()
    }

    fn stats(&self) -> OffloadStats {
        self.inner.stats()
    }

    fn profile_tick(&self) {
        self.recorder.tick();
    }

    fn experts(&self, job: &Experts<'_>, rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
        self.recorder.record(job);
        self.inner.experts(job, rest)
    }

    fn matvec(
        &self,
        data: &[u8],
        ty: strata_gguf::GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        self.inner.matvec(data, ty, rows, cols, x, out)
    }

    fn matvec_group(&self, jobs: &mut [Job<'_>], x: &[f32]) -> bool {
        self.inner.matvec_group(jobs, x)
    }

    fn ffn(
        &self,
        up: Stored<'_>,
        down: Stored<'_>,
        x: &[f32],
        inv: f32,
        clamp: f32,
        out: &mut [f32],
    ) -> bool {
        self.inner.ffn(up, down, x, inv, clamp, out)
    }
}

/// Wraps `inner` only when route saving was requested; otherwise returns it unchanged.
pub(crate) fn wrap(
    inner: Arc<dyn MatvecOffload>,
    recorder: Option<RouteRecorder>,
) -> Arc<dyn MatvecOffload> {
    match recorder {
        Some(recorder) => Arc::new(ProfileOffload { inner, recorder }),
        None => inner,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_engine::offload::MatvecOffload;
    use strata_testkit::moe_engine::with_bytes;

    struct Mock;

    const MEMORY: strata_engine::offload::StoreMemory = strata_engine::offload::StoreMemory {
        experts: 7,
        bytes: 9,
        auto: true,
    };

    impl MatvecOffload for Mock {
        fn store_memory(&self) -> Option<strata_engine::offload::StoreMemory> {
            Some(MEMORY)
        }

        fn store_failures(&self) -> u32 {
            3
        }

        fn matvec(
            &self,
            _data: &[u8],
            _ty: strata_gguf::GgmlType,
            _rows: usize,
            _cols: usize,
            _x: &[f32],
            _out: &mut [f32],
        ) -> bool {
            false
        }
    }

    fn save_options(path: &Path, every: Option<Duration>) -> ProfileOptions {
        ProfileOptions {
            load: None,
            save: Some(SaveProfile {
                path: path.to_owned(),
                every,
            }),
        }
    }

    fn load_options(path: &Path) -> ProfileOptions {
        ProfileOptions {
            load: Some(ProfileFile {
                path: path.to_owned(),
            }),
            save: None,
        }
    }

    // covers S27-R027
    #[test]
    fn route_save_uses_stable_blocks_and_deterministic_counts() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("learned.strp");
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            let prepared = prepare(set, &save_options(&path, None)).unwrap();
            assert!(prepared.uploads.is_empty());
            let offload = wrap(Arc::new(Mock), prepared.recorder);
            let stacks = nemochonk::expert_stacks(set).unwrap();
            let (_, up, down) = stacks[0];
            let ids = [4, 4, 1];
            let token = [0, 0, 0];
            let x = vec![0.0; up.cols];
            let job = Experts {
                up,
                down,
                ids: &ids,
                token: &token,
                x: &x,
                inv: 1.0 / nemochonk::RELU_CLAMP,
                clamp: nemochonk::RELU_CLAMP,
            };
            assert!(offload.experts(&job, &mut |_held: &[bool]| {}).is_none());
            drop(offload);

            let profile = Profile::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!((profile.n_layers, profile.n_expert), (6, 8));
            assert_eq!(profile.ranked, [(2, 4), (2, 1)]);
            let (layers, experts, counts) =
                counts_from_bytes(&std::fs::read(counts_path(&path)).unwrap()).unwrap();
            assert_eq!((layers, experts), (6, 8));
            assert_eq!(counts.len(), 6 * 8);
            assert_eq!(counts[2 * 8 + 4], 2);
            assert_eq!(counts[2 * 8 + 1], 1);
            assert_eq!(counts.iter().sum::<u64>(), 3);
        });
    }

    // covers S27-R025, S27-R027: a method with a default body is easily forgotten in a wrapper
    #[test]
    fn the_recorder_hides_nothing_of_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("learned.strp");
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            let prepared = prepare(set, &save_options(&path, None)).unwrap();
            let offload = wrap(Arc::new(Mock), prepared.recorder);
            assert_eq!(offload.store_memory(), Some(MEMORY));
            assert_eq!(offload.store_failures(), 3);
        });
    }

    // covers S27-R027: a new ranking beside older counts would be a pair that never was
    #[test]
    fn a_profile_is_not_saved_without_its_counts() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("learned.strp");
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            let options = save_options(&path, Some(Duration::ZERO));
            let prepared = prepare(set, &options).unwrap();
            // a directory in the place of the counts file, which the save cannot replace
            std::fs::create_dir(counts_path(&path)).unwrap();
            let offload = wrap(Arc::new(Mock), prepared.recorder);
            let stacks = nemochonk::expert_stacks(set).unwrap();
            let (_, up, down) = stacks[0];
            let x = vec![0.0; up.cols];
            let job = Experts {
                up,
                down,
                ids: &[0],
                token: &[0],
                x: &x,
                inv: 1.0,
                clamp: 1.0,
            };
            offload.experts(&job, &mut |_held: &[bool]| {});
            drop(offload);
            assert!(!path.exists());
        });
    }

    // covers S27-R027
    #[test]
    fn a_zero_interval_disables_periodic_but_not_the_final_save() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("learned.strp");
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            let prepared = prepare(set, &save_options(&path, Some(Duration::ZERO))).unwrap();
            let offload = wrap(Arc::new(Mock), prepared.recorder);
            let stacks = nemochonk::expert_stacks(set).unwrap();
            let (_, up, down) = stacks[0];
            let ids = [0];
            let token = [0];
            let x = vec![0.0; up.cols];
            let job = Experts {
                up,
                down,
                ids: &ids,
                token: &token,
                x: &x,
                inv: 1.0,
                clamp: 1.0,
            };
            offload.experts(&job, &mut |_held: &[bool]| {});
            offload.profile_tick();
            assert!(!path.exists(), "zero must disable the periodic write");
            drop(offload);
            assert!(path.exists(), "drop still saves the learned profile");
        });
    }

    // covers S27-R027
    #[test]
    fn preparation_reparses_a_profile_at_each_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("changing.strp");
        let mut counts = vec![0; 6 * 8];
        counts[2 * 8 + 4] = 1;
        std::fs::write(&path, Profile::from_counts(6, 8, 0, &counts).to_bytes()).unwrap();
        let options = load_options(&path);
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            assert_eq!(prepare(set, &options).unwrap().uploads.len(), 1);
            std::fs::write(&path, b"broken after selection").unwrap();
            let error = prepare(set, &options)
                .map(|_| ())
                .expect_err("the replacement is bad");
            assert!(error.contains("magic"), "{error}");
            assert!(error.contains(path.to_str().unwrap()), "{error}");
        });
    }

    // covers S27-R027
    #[test]
    fn backend_preparation_refuses_an_unsupported_stack_kind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kind.strp");
        let mut counts = vec![0; 6 * 8];
        counts[2 * 8 + 4] = 1;
        std::fs::write(&path, Profile::from_counts(6, 8, 0, &counts).to_bytes()).unwrap();
        let options = load_options(&path);
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            let error = prepare_for_backend(set, &options, &[GgmlType::F32])
                .map(|_| ())
                .expect_err("MXFP4 is not F32");
            assert!(error.contains("backend supports F32"), "{error}");
            assert!(error.contains(path.to_str().unwrap()), "{error}");
        });
    }

    // covers S27-R027
    #[test]
    fn preparation_refuses_foreign_dimensions_and_bad_sidecars_by_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("foreign.strp");
        let counts = vec![0; 5 * 8];
        std::fs::write(&path, Profile::from_counts(5, 8, 0, &counts).to_bytes()).unwrap();
        with_bytes(&strata_testkit::tiny_nemochonk_mxfp4(5), |set| {
            let options = load_options(&path);
            let error = prepare(set, &options)
                .map(|_| ())
                .expect_err("foreign dimensions");
            assert!(error.contains("dimensions"), "{error}");
            assert!(error.contains(path.to_str().unwrap()), "{error}");

            std::fs::write(counts_path(&path), b"not an STRC file").unwrap();
            let error = prepare(set, &options)
                .map(|_| ())
                .expect_err("a bad sidecar");
            assert!(error.contains(".counts"), "{error}");
            assert!(error.contains("device.expert_profile"), "{error}");
        });
    }
}
