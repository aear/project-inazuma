# Optional local song references

`local_media_options` is a voluntary personal-tool command. It accepts a caller-supplied
`title`, optional music-drive-relative `directory`, and optional opaque `source_url`.
It requires the existing process-local voluntary capability and a sealed command.
Incoming messages, URLs and titles cannot confer that authority.

The command offers MP4/WAV filename candidates from the configured music drive.
Unicode/case/punctuation normalization and the presentation prefix `Ina Sings:`
can match a song folder and its local files. Exact normalized names and partial
word overlap are reported separately. Live/remix/stem qualifiers are retained;
similarity does not establish the same recording or verify a video's title.

One lookup admits at most 256 directory entries, followed by at most four
exact-title child folders with 64 entries each. Pages disclose incomplete
prefixes. Coverage is always labelled non-exhaustive. Other directories can be
chosen in later lookups; no recursive scan or persistent index is built.

Lookup reads filename/size metadata, not media payloads. It does not fetch a URL,
choose a recording, launch a player, infer permission to learn, update learned
associations, or create private storage. Defer and decline remain options.
Returned source URLs are private tool data, not verified content provenance.

## Remaining work

This is discovery, not a new player. The file explorer's text view does not decode
MP4/WAV, and arbitrary host launch commands remain unavailable. A future local
player needs a separate deliberate selection, virtual-display/private-audio
routing, finite playback/stop controls, decoder/resource limits and validation.
No YouTube content acquisition is added. Automatic URL-title retrieval is absent;
the caller must supply the title.

Filename-only matching may miss alternate spellings or truncated titles. Partial
matches are provisional hints; different media files are never collapsed into a
single confirmed identity. Bounds limit enumeration, not the time a stalled
filesystem syscall can take. No background scan, worker or polling is added.

## Verification

Isolated source-only focused checks: 73 passed on the core interpreter and 48
passed on the bridge interpreter. The explicitly versioned
`local_media_references` benchmark has 11/11 synthetic candidate cases on each.
Historical V1 is `not_available`, because the pinned catalog lacks this matcher;
existing browsing is not scored as a failed matching capability. Measurements do
not establish Ina's comprehension, preferences, adoption or live playback.

## 16 December update

Optional fixed local playback is now supplied separately. See [the playback and developmental-record guide](local_playback_and_recorded_development_2026-12-16.md) for choices, limits and validation. Filename discovery itself still does not start playback.
