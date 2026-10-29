# S12f — Slot save/restore (`POST /slots/0?action=save|restore`)

Status: drafted from upstream `Service.slot_action`, `slot_filename_problem` and `test_slots.py` (read); llama-server compatible API. The "slot" is the conversation the engine holds: its latest full-prompt snapshot in the prefix cache (S10). One slot (id 0).

- **S12f-R001 Endpoint:** `POST /slots/{id}?action=save|restore` with JSON `{"filename": NAME}`. Disabled (501, message names `slot_save_path`) unless `server.slot_save_path` is set. Order of checks: 501, id != 0 → 400, action not save/restore → 400, file name → 400, restore of a missing file (not following links) → 404; only then does it wait for the FIFO and touch the engine. Save with nothing to save → 400.
- **S12f-R002 File names:** one plain name: non-empty string, at most 200 bytes, no control characters, none of `/ \ : * ? " < > |`, no leading dot (temporary files use it), no trailing dot or space, first dot-segment not a Windows device (`CON PRN AUX NUL COM1-9 LPT1-9`). Files live directly in `slot_save_path` (created 0700), written 0600 via tmp+fsync+rename.
- **S12f-R003 Answers:** save → `{"id_slot":0,"filename":NAME,"n_saved":TOKENS,"n_written":BYTES,"timings":{"save_ms":MS}}`; restore → `{"id_slot":0,"filename":NAME,"n_restored":TOKENS,"n_read":BYTES,"timings":{"restore_ms":MS}}`. A file that does not belong to this model (message names the model *fingerprint*) or is damaged/mismatched is a 400 error, never a silent success. Errors: `{"error":{"code":N,"message":…,"type":"invalid_request_error"|"server_error"}}`.
- **S12f-R004 Protection:** control rules of S12h-R007 (JSON only, own-page origin, Host check).
- Format and model binding: S10-R004/R006 (`strata_engine::slotfile`: magic, version, model fingerprint = `ModelId`, ids, logits, state, SHA-256).

Tests: `crates/strata-server/tests/slots.rs`, `crates/strata-engine/tests/slotfile.rs`. Not done: restore through the real engine verified only by the engine round-trip test and a manual run; no progress keep-alive (saves are fast); parallel-request interaction (no parallel mode).
