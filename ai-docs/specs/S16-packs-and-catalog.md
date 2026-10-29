# S16: Model files, "packs", catalog, downloads

Status: **R002 (`GgufSet::model_id`, three SHA-256 digests) and R005 (`GgufSet::check_complete`, called by CpuEngine at open/load: the truncated Distill file now fails fast with the cut tensor named instead of a SIGBUS risk) implemented and tested; R001 holds (no pack step exists); R004 downloads, R006, R007 not started.** Original status: drafted, shallow. Crate target: `strata-models`.

## Purpose
Upstream converts the downloaded GGUF into a "pack" (repacked dense weights + tokenizer + conversion manifests) before first use, and keeps separate MTP/draft files. Decide what we keep, what we drop, and how model files are found, verified and downloaded.

## Sources studied
Real pack `/var/lib/strata/Strata-data/packs/swift-iq2_xs` (listing, `index.txt` head, `conversions.json` head, `native_experts.txt`), `tools/strata_tokenizer.py extract()`, `docs/MODELS.md`/README catalog tables, MTP dir listing, `strata_control/{models,discovery}.py` file names. Not read: `setup.py`, `iq_pack.py`, `pack_index.py`, `models.py`.

## Findings
- Pack = `dense.bin` (1,538,035,200 B: every non-expert weight except the embedding/PLE tables, **converted**: e.g. F32 routers → BF16 per `conversions.json`, norms folded, 64-byte aligned, `index.txt` v3 lists 1079 tensors with offset/size/type/dims), `native_experts.txt` (per layer: `gu_type d_type offset blob_bytes gate_off up_off down_off [shard]`, absolute offsets into the original GGUF shards, `n_expert 512`, total 35,454,976,000 bytes), `conversions.json` (provenance of each converted tensor, `compat_bf16:false`), `tokenizer/` (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja). **Experts are never copied: they are read from the GGUF at those offsets.**
- Cross-check of our geometry: layer 0 `blob_bytes 1,510,400` = 2×IQ2_S(640×2560) 524,800 + Q2_0(2560×640) 460,800 ✓; layer 1 `1,305,600` = 2×IQ2_XXS 422,400 + 460,800 ✓.
- MTP: `mtp/mtp-q2_0.gguf` (889 MB, 31 tensors) + `mtp/rt/` (runtime repack: `dense.bin`, `experts.bin`, `draft_vocab.bin`, `dense.txt`), inventory/manifest JSON.
- Catalog (README/MODELS.md): Qwen3.8-Flash-Next (ISTA-DASLab Q2_0, IQ2_XS, IQ3_XXS, IQ3_S; Coder IQ1_M; Unsloth UD-IQ4_XS…Q8_0; Gyro-S/M; Swift 1.5; NVFP4; OrcaRouter), Qwen3.6-35B-A3B (Unsloth UD-Q4_K_XL, UD-Q6_K_XL, Q8_0), DeepSeekV4.1-Flash (239-508 GB sets). Sources: Hugging Face repos.

## Decisions / requirements
- **S16-R001 (decision) No pack step.** The engine loads GGUF directly (mmap) and derives any repacked/dense-resident layout in memory at load (BF16 conversion of F32 routers, VRAM-resident copies); optional on-disk cache of derived data is a *performance* feature keyed by (file sha256/size+mtime, engine format version) and always safe to delete. Removes a whole class of stale-pack/config mismatch failures. Cost: slower first load (bounded; measure).
- **S16-R002 Model identity:** `ModelId = (arch, hparams hash, tokenizer hash, quant-mix hash)` computed from GGUF metadata+tensor directory (not file bytes) in < 1 s; used by slot files (S10), caches, `models list`.
- **S16-R003 Discovery** (**S14-R010**): directories scanned for `*.gguf` (+ `-0000N-of-0000M` sets), complete-shard check via `split.count` and tensor counts; MTP file discovered next to the model or via config `mtp.path`.
- **S16-R004 Downloads** (`strata models pull`; **implemented** in `strata-cli::download` with `ureq` 3 (alternatives: `reqwest`, shelling out to curl): `.partial` + `flock`, Range resume, ignored-Range restart, size and optional sha256 check (mismatch deletes), disk-space preflight with reserve, https only (plain http to loopback for tests), safe `.gguf` names, never overwrites; tested against a local HTTP server. **Not done:** embedded catalog / model names (only URLs), sha256 from the HF API, license printing (R006), concurrent multi-shard pulls. **HTTPS itself (rustls) is not exercised by any test.** Original text) HTTPS with Range resume, per-file sha256 from the HF API/`.sha256` where available, `.partial` file + atomic rename, bandwidth/disk-space preflight, progress callback, no concurrent writers (lock). Catalog is a small embedded TOML (name, repo, files, sizes, sha256, arch, min VRAM/RAM hints) — **our own**, not upstream's `setup.py` tables; user can add entries.
- **S16-R005 Integrity:** refuse to load GGUFs with truncated data (size < data_start + max(offset+size)); the partially downloaded `Qwen3.8-35B-A3B-Distill-Q6_K.gguf` (515 MB, local) is the negative fixture.
- **S16-R006 Licenses:** catalog entries carry license names/links; `models pull` prints them; the Swift/ISTA/Qwen licenses differ ("swift-open-license-1.0", MIT upstream engine etc.).
- **S16-R007 Draft vocab / expert profile files** (`data/draft_vocab*.bin` 160-425 KB, `expert-profile*.bin`): shipped with our releases as data assets (formats: profile = S08; draft_vocab = `[UNVERIFIED]` list of token ids); license check for redistribution (MIT upstream).

## Tests
GGUF completeness checks (positive: Swift shards, Qwen3.6 IQ2_M; negative: truncated Distill file); `ModelId` stability (same file → same id across runs; changed tensor → changed id); download resume with a local HTTP test server (range, interruption, corruption); catalog parse tests.
## Open questions
O1 First-load cost without a pack (measure on Swift 64 GB). O2 Whether to support upstream packs as inputs (no). O3 `draft_vocab.bin` format.
