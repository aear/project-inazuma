# Chosen local playback and developmental records

## Playback

The personal-tool catalog exposes `local_media_play(path, seconds=300, start=0)`,
`local_media_stop`, and `local_media_status`. Playback requires a sealed local
voluntary command. The existing private desktop socket carries only the fixed
play/stop/status requests; external text cannot mint that process-local authority.
The socket remains a same-user desktop control boundary, not a remote trust API.

Only a relative MP4/WAV path beneath the configured music drive is accepted.
Each path component is opened without following symbolic links. The file must
be regular, have a matching initial container header, and fit within 2 GiB.
The decoder reads an opened descriptor so filename replacement cannot substitute
another inode. This is not a content hash or an immutable snapshot of a file
being edited in place.

One player or preparation job is allowed at a time. Preparation runs off the desktop control thread. Status and cancellation do not wait for HDD reads. A cancelled job that resumes after a disk stall receives no decoder execution grant. It keeps its one reserved preparation slot until the I/O returns, preventing runaway retries. After launch, that same owner thread waits passively for the finite decoder to exit, so [Linux parent-thread death handling](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html) cannot kill the audio service merely because preparation finished.

One player is allowed at a time. A chosen interval lasts 1..900 seconds and can
start at an integer offset 0..86400 seconds. Explicit stop and workspace shutdown
stop the player and its audio service. A finite wall-time watchdog also applies
while paused. There is no autoplay queue or automatic retry.

The decoder's separate filesystem exposes the selected read-only media, system
libraries, its virtual X socket and a dedicated audio socket. It has no network,
physical sound device, library-directory mount or live-state mount. Only MOV/WAV
demuxers and local file protocol are enabled. CPU decoding/filtering and the
software renderer are capped to one worker each. Per-process virtual address
space is capped at 4 GiB, a single decoder allocation at 64 MiB, temporary mounts
at 64 MiB each, and file size at 64 MiB. These are containment ceilings, not
resident-memory targets or a proof against decoder vulnerabilities. Inherited tighter resource limits and cgroup membership remain effective; the worker may only lower inherited soft/hard limits.

The audio server has exactly one virtual sink, `ina_media_private`. A fixed
policy-only manager shares its private process namespace; hardware discovery is
not enabled. The user audio server is never mounted into the decoder. Its native
and Pulse sockets are in an owned private temporary directory independent of
repository depth. They disappear on stop. A bounded exact-default-sink handshake guards cold startup before the decoder receives its execution grant. Playback status exposes the private
monitor/socket for optional sensory use. Ordinary microphone/output recording
is not rerouted. Existing chosen local-file audio digestion remains a separate
route; playing alone does not automatically digest, retain or train on audio.

`process_running` and exit codes describe the player, not whether Ina perceived,
understood, liked or freely endorsed a recording. Decoder errors are a bounded
8 KiB process-local diagnostic with no instruction authority. They are not thought
traces. Status does not claim that a zero decoder exit code proves perception.

## Goals and reasoning tendencies

The existing append-only chosen-intention journal accepts `reasoning_tendency`
as an additional optional kind, alongside goals, tasks and decisions. Ina can
choose exact native or English wording, revise it, defer it or withdraw it.
Nothing infers tendencies from private thoughts or silently changes her policy.
Existing records and SQLite rollback/full-sync behaviour remain intact; no live
schema migration, reset, baseline adjustment or record creation is performed
by installation. Older software that does not understand the new kind may reject
mixed metadata pages. Retain the updated reader if such records exist; source
rollback is not a learned-data conversion.

A consistent read transaction collects bounded metadata pages separately for
goals/tasks and reasoning tendencies, including closed records. Closed/revised
items remain witnesses: completion is not treated as memory loss. The bootstrap
adds journal-recoverable dimensions while retaining the original fragment-based
status, score, missing anchors and evidence limitations. No fragment scan occurs
on boot. Retrieval of chosen text still requires a voluntary action; no goal is
automatically resumed.

The monitor reports these sources separately using metadata only. The existing
fragment continuity percentage is not inflated to close an unmeasured category.
A journal reference proves availability of an explicit record, not persistence
of a reasoning behaviour. Missing observations in bounded pages are not certified
loss. `recorded_development.recovery_inventory(memory_root)` declares the fixed
journal artifact for the existing explicit offline capsule workflow. It does not
start backups, scan memory, move stores or certify a complete developmental
backup. An older capsule does not acquire new journal records automatically.

## Language

The surface interpreter recognises direct preference and experience questions,
including past tense and quoted titles. Literal quoted labels retain exact source
spans and have no instruction authority. Reported, conditional, multi-question
and other-person forms are not promoted into Ina's experience. This bypasses an
inappropriate generic grammatical repair; it supplies no scripted opinion or
invented listening history. Pronouns/topics remain ungrounded unless a separate
source resolves them. Native expression, clarification, refusal and silence remain
available.

## Evidence and limits

Focused isolated checks passed on core and bridge interpreters. Generated WAV
and MP4 playback produced real private-monitor samples and a window on a
standalone X server; explicit stop worked. These are component tests, not a live
Ina trial. Isolated recovery after deleting the fixture's primary copy restored
chosen goal/tendency text and revision history. No actual goals, tendencies,
preferences or private thoughts were inserted or inspected.

Versioned registry entries: `local_media_playback`, `recorded_development`, and
`language_experience_questions`. Historical source is pinned to
`c7fd3f119a6781ef5a6c89653fcb4408708ebd20`. Historical playback is unavailable;
existing discovery is not scored as failed playback. Conditional per-recognised-
request checks and new development cases have different denominators: inspect
component results rather than comparing aggregate percentages.

The first development player failed unintentionally under strict resource limits;
an early host-server routing test also reached the user's speakers. That design
was replaced by the physically disconnected private audio service. The first
resource probe exposed a 77-thread renderer pool and an idle cold-frame outlier;
the renderer was capped and cold/warm measurements retained separately.
Production audio-xrun instrumentation and Ina's live perceptual uptake remain
unavailable. The compact recovery tooling still covers only its declared files,
not every learned archive or the complete system state.

Mesa renderer worker configuration follows the installed driver's supported
[LP_NUM_THREADS control](https://docs.mesa3d.org/envvars.html). PipeWire access
and policy configuration were checked against installed 1.6.12 documentation;
no default host audio settings were changed.
