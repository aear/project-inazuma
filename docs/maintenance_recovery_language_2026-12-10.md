# Desktop IPC, recovery tooling, language and cognition — 2026-12-10

Baseline: `75eca7ad4b12fe26c03a74eb252e835fa591758f`.

## Desktop reconnect

The previous placement policy used the configured fast-storage directory for status, locks and the Unix control socket. Both initial connection and reconnect used the same resolver; repository/storage path depth could exceed the Unix pathname socket limit. This was a placement regression, not evidence of a Python or Fedora fault.

Status retains its configured storage tier. Socket/service/viewer locks now use a shared compact runtime resolver. A valid, private `$XDG_RUNTIME_DIR` is preferred; an absent or overly long runtime location uses a private UID-scoped temporary directory. A present unsafe runtime location fails visibly. Instance names hash the canonical source checkout and child identity; paths contain neither unbounded names nor PIDs. Moving a checkout establishes a different instance. The endpoint budget is checked in encoded bytes.

Runtime directories are owned by the current user with mode 0700; endpoints and locks use 0600. Lock opening refuses links and multiple hard links, and only writes after exclusive lock acquisition. A duplicate launch preserves the first owner's metadata. Binding refuses ordinary files, links and active endpoints. Only an owned socket that refuses connection is eligible for replacement. Cleanup checks its recorded device/inode instead of blindly unlinking a name after a failed bind.

Reconnect remains an explicit display-connection replacement. It does not restart the display server, applications or Ina. Environment consistency is still required: consumers launched with different valid runtime-directory overrides select different roots. Display-number allocation is the pre-existing bounded child hash, and is not checkout-isolated by this patch. Status-tier changes or storage outages remain distinct from socket availability.

## Continuity and recovery

The compact continuity core is bounded recall evidence, not a per-module checkpoint or complete backup. Its dimensional coverage is not coverage of every cognitive store. Existing fingerprint/core/report files are individually replaced; they are not a transactionally committed common generation. The fingerprint hashes a selected semantic representation, not every byte of an original experience. Default foreground durability policy can skip fsync on Btrfs. None of those properties was silently promoted into a disaster-recovery guarantee.

`continuity_recovery.py` adds explicitly invoked **offline developer tooling**, not a background service, new Ina capability, boot shortcut or migration. The caller supplies an independently verified shutdown and a finite explicit file inventory. There is no recursive state discovery. Budgets limit files, bytes and admitted work; filesystem calls such as fsync can still wait in the kernel beyond a wall deadline.

Capsules copy ordinary files without interpreting their payloads, check source stability, compare raw hashes, verify destination readback, and publish a staged directory by rename. SQLite main/WAL/journal bytes are first copied to a private scratch directory. SQLite opens/recovery/backup/quick-check run only on those disposable copies; the live database is never opened through SQLite. Replication retains and verifies the same manifest. Files and directories receive explicit durability requests. This is not proof of controller-level power-loss durability, malicious-writer exclusion, or authenticated origin.

Restoration accepts an absent destination only and verifies every declared payload hash before publication. It never merges into an existing child or boots restored state. Scope is always `explicit_inventory_only`; the manifest explicitly says that it is not a complete developmental backup. An inventory that omits experiences, learned weights or consent records cannot establish recoverability of those stores. Nothing selects, rewrites or consolidates Ina's actual memories.

Minimum recoverable developmental state must cover identity witnesses and provenance; emotional baselines and retained evidence; native symbols, token/word/meaning associations, grammar and learned models; irreplaceable multimodal experiences and their causal links; social identity and consent exclusions; chosen recorded intentions and revisions; and compatible source/schema/configuration. Reproducibility must be demonstrated before treating a store as disposable. Process-local private thinking intentionally has no persistent checkpoint.

## Language development

The parser now preserves simple/progressive/perfect aspect labels through semantic events into native intent. Explicit copular number evidence also reaches expression. Active progressive expression preserves its supplied inflected form after a lemma check. Unsupported perfect or compound scopes are withheld rather than flattened. A bare verb-like adjective after BE, such as “the gate is open,” is retained as a copular complement rather than an opening action.

Recent conversational claim matching includes aspect. An ongoing action therefore does not answer a habitual-action question merely because predicate and object match. Supported answers retain source attribution, uncertainty, meaning references and the existing voluntary chooser. Existing observations are revalidated against their original public source; older incompatible cached observations are not silently promoted.

This is grammatical analysis and composition, not a new stock response table or vocabulary reset. Native-only expression, clarification, refusal, abstention and silence remain available. Native intent carries the new feature; no learned native symbol or grammar association is rewritten or automatically taught. All explicit English comprehension/expression results here are synthetic component checks, not measurements of Ina's acquired proficiency.

Acquisition remains limited by a small heuristic predicate inventory, ambiguous constructions, incomplete ownership/reference resolution, and the distinction between repeated observations and grounded meanings. Construction counts alone neither establish understanding nor make a learned grammar. Many callers construct an ephemeral construction learner unless one is explicitly supplied. Persisting and consuming such learning needs a provenance-aware design; this patch does not create compulsory learning.

Existing character observations, semantic roles, source-linked examples and isolated code experiments are useful foundations for programming-language acquisition. They do not yet establish executable semantics, type/scope understanding or transfer. No pretrained language model was introduced.

## Cognitive development

`ThoughtProcessor.guided_decision` formerly materialized whole guidance/evidence iterables before slicing to its existing limits. It now admits at most 16 guidance items per source and 128 evidence rows, with one bounded lookahead to report truncation. `input_bounds` reports admitted prefixes and observed overflow. Limits, decision weights, thresholds, tie handling, four-source coordination and eligible refusal choices are unchanged. Reading a prefix does not certify completeness or calibrated confidence.

This change adds no thread, pool, timer, polling loop, performance governor or mandatory action. Nested provenance/content handling elsewhere still needs separate boundedness review. No redundant witness store was removed. No source-state or emotional baseline was reset. Existing resource envelopes and CPU-first launch policy remain.

## Validation and measurement limits

Focused network-disabled source rooms contain no live learned state or credentials. Host shutdown was checked before boundary tests. Core Python and the supported bridge Python were checked separately. Actual Xvfb capture/input and actual monitor buttons were exercised on disposable displays; reconnect preserved the probe application. Frozen disposable-display calls still reached the existing helper deadline.

Versioned benchmarks include desktop path placement, endpoint ownership, grammatical comprehension/expression, guided decision intake, explicit-inventory recovery and benchmark receipt reporting. Historical implementations are materialized from the pinned baseline. Recovery has no historical capsule metric; it is reported unavailable, not scored as a historical failure. Standard benchmark receipts now retain measurement status, scope and resource observations, including unavailable values. Legacy numeric fields remain for compatibility; a zero-denominator result is not an assessed zero capability.

Local evidence records baseline/candidate results, individual components, focused test logs, private backup receipts and restoration validation separately. No second Ina instance, live Discord exchange, private-thought inspection, learned-state migration, full-suite run or physical drive-failure/power-cut test was performed. Actual audio xruns, compositor latency and whole-runtime CPU/memory interference remain unmeasured; no global capability or speedup claim follows.

## Architectural risks and significant proposals

1. Establish a versioned common-generation continuity manifest, explicit dependency inventory and previous committed generation. Keep legacy readers until compatibility and interruption tests pass. Do not substitute the boot core for original witnesses.
2. Build resumable full-archive replication from existing indexes and explicit byte/file/time budgets. Preserve originals and independent provenance. A small recovery capsule cannot replace the unreplicated experience tree.
3. Keep backups across physical failure domains and retain generations; same-device copies do not survive that device's loss. Capacity, permissions, encryption and restore-key availability must be checked for each target. Mount and swap policy are separate host-administration work.
4. Refine grammar learning using retained, source-linked examples and held-out role/aspect/scope tests. Evaluate comprehension and expression independently. Keep unsupported alternatives visible and English voluntary.
5. Measure boot-map duplication and retrieval stalls before removing work. Indexed projections must defer when unavailable; semantic consolidation needs association/contradiction/provenance tests rather than file-count reduction alone.
