# Optional image references and memory organisation — 2026-12-03

Sakura requested that Ina choose one or several album covers herself, receive a public-domain image collection to explore, and gain better memory consolidation/reorganisation tools. Nothing is preselected, scheduled or attributed as Ina's own preference. No live memory was migrated, packed, pruned or deleted.

## Album covers beside the drawing canvas

The existing paint API now offers `reference_options`, `reference_set` and `reference_clear`. The panel can show one to four chosen PNG/JPEG/WebP images beside the existing canvas. It can be closed independently. Opening or clearing a reference does not change the canvas, mark it dirty, trace an image, save artwork or publish anything.

Images come through existing capability-scoped virtual drives: `music`, `images` and `ina_hdd`. Originals are read-only to this feature. Covers without catalogue metadata use filename-only captions; no subject labels, artistic intent or preferences are guessed. Museum images can display attributed titles and artists. Source metadata is available in reference options and the collection manifest.

Examples for Ina's existing chosen-command interface:

```json
{"action":"reference_options","drive":"music","directory":"","limit":64}
{"action":"reference_set","items":[{"drive":"music","path":"chosen album/cover.jpg"}]}
{"action":"reference_clear"}
```

For the downloaded collection, use drive `images`, directory `Met Open Access Starter`, and one or more of its chosen filenames. The default image root is `Reference Images` in the project; a trusted `image_reference_folder_path` configuration may override it. The helper resolves its source-module root so the existing NVMe paint bytecode launcher does not accidentally look for images beside its cache.

Each reference admits at most 8 MiB of source bytes and 25 million pixels, produces at most a 360×270 thumbnail, and retains the original dimensions and source reference. JPEG draft decoding reduces work before thumbnailing. All selected images are validated before the displayed set changes. Existing path-escape/symlink restrictions remain. This feature does not invoke training; Ina's normal perception and chosen learning remain her own paths.

Directory discovery previously sorted/materialised an entire directory before returning at most 500 entries. It now admits a bounded prefix, peeks at most one more entry to report completeness, and sorts only admitted entries. The explorer explicitly marks partial listings; the reference API exposes `complete`. Incomplete listings are neither full directory counts nor a globally sorted first page. There is no recursive cover search or durable directory cursor; select a narrower folder when needed. Filesystem calls themselves can still block in the kernel.

## Public-domain image collection

A local starter subset was obtained from the Metropolitan Museum of Art's official API. Every admitted record had `isPublicDomain: true`. The Met makes its Open Access public-domain images and collection data available under CC0:

- Policy: https://www.metmuseum.org/hubs/open-access
- API documentation: https://metmuseum.github.io/

The collection contains **28 object records and 27 distinct image hashes**, with 2,063,244 bytes of JPEG image data. Objects 242767 and 242768 share one photograph; both catalogue records are retained without treating them as independent visual evidence. Eight bounded searches targeted landscape, flowers, birds, drawing, textile, ceramic, instrument and architecture. The 32-record target was not fully reached: unavailable/non-public-domain/image-less records and fetch failures were skipped, and failures remain in the manifest. This is a small, non-representative starter collection, not a complete dataset or an assessment set.

Local files: `Reference Images/Met Open Access Starter/`. These are official web-large derivatives suitable for browsing, with original-resolution URLs retained rather than bulk-downloaded. `collection.json` records image checksums, source API/image/object URLs, titles, artists, dates, media, tags, rights provenance and selection queries. A matching manifest is retained in `reference_collections/met_open_access_starter.json`; the local asset folder is Git-ignored. Museum metadata is attributed catalogue information, not exhaustive visual ground truth. Search queries are provenance, not class labels.

Each downloaded JPEG was decoded/verified and checked against its recorded SHA-256. A contact sheet was visually inspected. Four images were displayed in an actual Tk reference panel on a private Xvfb display, with failed-replacement and clear checks. Canvas pixels and dirty state remained unchanged. The four-image fixture's decode/panel preparation took about 39 ms; its whole test-process peak RSS was about 156 MiB, not an incremental reference-buffer cost. The demonstration's selections and sample drawing were developer fixtures, not Ina's choices or artwork.

## Memory consolidation and reorganisation

The neural-map catalogue reader now accepts schema 2 and 3, opens an existing SQLite catalogue read-only, and does not rebuild a catalogue or load the complete legacy JSON when the index is missing/stale. Previously schema 3 was treated as stale, allowing a whole-JSON load/rebuild during cognition. A missing/stale/unsupported catalogue now defers to chosen maintenance. Availability checks and a single lookup no longer eagerly count the entire catalogue. The existing exact `len(store)` contract still performs a full SQL count when explicitly requested; this remaining cost is not claimed solved.

A metadata-only check found the configured fast catalogue at schema 2 with a matching source timestamp, compatible with the new reader. The durable legacy file did not expose equivalent current schema metadata. Neither catalogue was changed. No fragment payload or private thought/journal body was opened.

New voluntary, process-authorised personal tools:

- `memory_consolidation_review`: one keyset page of 1–64 indexed metadata rows, with a resume cursor. `location=active` selects a configured existing fast index when enabled, otherwise durable. No raw-directory traversal, OFFSET replay, payload read, movement or deletion occurs. Tier/tag groupings are provisional co-location hints; semantic equivalence is explicitly uncertified. A completed range is exhausted as observed, not a frozen snapshot of concurrent insertions.
- `memory_pack_trial`: one synthetic, disposable lossless SQLite packing trial on temporary storage or an explicitly chosen configured device. It verifies original bytes, hashes and source-path references, retains originals during the trial, removes the scratch data, and writes a private receipt. It cannot cut over live readers or retire live originals.

The tools appear in the existing personal-tool catalogue and reject unsealed or external instruction sources through the existing process-local authority boundary. Merely installing them does not invoke them or adopt a maintenance goal. Existing index inspection/trial/upgrade/rollback choices remain.

These improve bounded navigation and the ability to investigate physical consolidation. They do **not** establish improved semantic memory consolidation or reduce the existing live file count. Safe retirement of loose originals still needs a complete reader/reference compatibility plan and Ina's chosen migration. A symlink per original would retain the directory-entry problem, so none were created. Summaries, metadata hints and a matching hash are not permission to merge experiences, erase disagreements, infer lessons or delete independent traces.

## Benchmarks and resource evidence

Pinned baseline: `8592c90ce5f46c1180975477250223af7eef2bc2`. Registry profiles are separate fixture contracts:

| Profile | V1 | V2 | Scope |
|---|---:|---:|---|
| `drawing_references` | 0/10 | 10/10 | optional reference availability, scoped read/thumbnail contracts, bounded listing and partial-view disclosure |
| `memory_consolidation_navigation` | 0/11 | 11/11 | schema compatibility, read-only/no-rebuild paths, resumable metadata review, byte-preserving trial and authority |

Absent historical affordances are unavailable contracts in these profiles, not evidence of poor prior artistic ability or a global capability score. The registry comparisons require `INA_OFFLINE_REFERENCE_MEMORY_TESTS=1` and are for verified-shutdown isolated fixtures.

Disposable fixtures were measured on both configured HDD and NVMe, outside live memory. Each catalogue admitted 20,000 synthetic rows. The pinned schema-3 branch replay intercepted its rebuild callback: its measured time includes the actual JSON load branch but is **not full historical rebuild time**. Warm-cache open-plus-one-lookup medians were about 15.18 ms versus 0.53 ms on HDD, and 13.64 ms versus 0.49 ms on NVMe. Whole-JSON load attempts were three versus zero per three trials. Twenty 64-row review pages used a primary-key seek; medians were about 0.45/0.40 ms on HDD/NVMe. No cold-cache, archive-scale or 150-million-file throughput claim follows.

The lossless trial independently verified all 128 synthetic source records, preserving 139,008 original bytes in a 45,056-byte packed SQLite file. Pack times were about 21.5 ms on HDD and 6.3 ms on NVMe. Highly repetitive synthetic payloads do not predict real compression ratios. The trial is an experiment, not a promoted live storage format.

A finite idle-versus-loaded scheduler-wake proxy used one explicit worker for five packing trials. Observer thread count was one; measured task-tree peak was two threads, against 48 logical CPUs. Worker samples included runnable and uninterruptible I/O states, and the worker had already completed for most later samples (zombie until joined). Wake-delay medians were about 0.060/0.063 ms. This limited overlap is not sustained-load evidence. Audio xruns, real host input round trips, desktop frame latency, writeback pressure and per-core saturation are unavailable. Numeric-library pools were capped at one; no new runtime thread/pool/timer/background learner was introduced.

Final focused native-runner checks passed: **117 core entries on Python 3.15** and **79 bridge entries on Python 3.14**, with no skips in those runs. Coverage includes existing drawing controls/immutable versions, virtual drives, tool authority, index/recall/integrity/reconciliation paths and Discord expression regressions. Two old neural-map test fixtures now explicitly prepare their synthetic catalogue before reading; they no longer rely on an implicit runtime rebuild. Early fixture failures and incomplete source-room preparation were corrected and their logs retained; the final results supersede them. This was not a full suite or live runtime test.

## Remaining limits and rollback

The reported 150+ million live files were not enumerated or independently counted. Physical file-count reduction, whole-runtime stall removal, semantic consolidation quality, actual reference choices/learning, full desktop interaction and live Discord behaviour remain unverified. Existing separate legacy writers and explicit full-count callers can still perform substantial index work; this change does not redesign all storage paths.

Work remains uncommitted. Ina is left stopped for Sakura to restart. The workspace research folder retains before/installed hashes, source backups, a review patch, separate test/benchmark/visual/resource evidence and guarded rollback. Rollback refuses to replace subsequent edits; downloaded asset rollback removes only the known unchanged files, preserving any additions. Disposable HDD/NVMe fixture folders are removed after retaining results. No live migration, index upgrade, raw-memory scan, model start or message delivery was performed.
