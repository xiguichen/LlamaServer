# Operating the device build

Read this when deploying changes to your iPhone.

## Reaching the phone

The app serves everything on port **8443**. There are two ways to reach it, and
the cable one does not depend on the network:

**USB (recommended) — pymobiledevice3 port forward.** Install it
(`pip install pymobiledevice3`), connect the phone by cable, trust the computer,
then:

```bash
pymobiledevice3 usbmux forward 8443 8443
```

This maps the phone's port 8443 onto `127.0.0.1:8443` on the machine, so every
URL in this document becomes `http://127.0.0.1:8443` — no device IP to look up,
no DHCP lease to go stale, no Wi-Fi dependency. Keep the forward running in a
terminal while testing; it dies with the process or if the phone disconnects.
(`usbmuxd` must be running — on Windows, install the Apple devices service,
e.g. via iTunes.)

**LAN — the device IP.** The phone's Wi-Fi address (currently `192.168.3.3`, but
it changes with DHCP): `http://<device-ip>:8443`. Use this when the phone is not
cabled; the address is shown in the app's status. `scripts/upload-ipa.sh`
requires `--url` for the LAN case only — with the forward above it defaults to
`http://127.0.0.1:8443`, and `scripts/bench.py` defaults to the same.

## Identify the build before concluding anything

Every build reports itself:

- `system_fingerprint` on any chat/completions response is `llamaserver-<sha>`
- the model-load line says
  `Model loaded (context …, build llamaserver-<sha>)`
  (`LlamaServerBuildSHA`, injected by CI)

A stale artifact and the current one are otherwise indistinguishable — this cost
two redeploys on 2026-10-17. The build id lives in `latest.json` / the log and
**not** in the file name (Files sorts by name, so a hash-suffixed name hides the
newest build).

## Logs

- **Pull them over HTTP** (no cable, no Files app): `curl 'http://127.0.0.1:8443/logs?name=inference&tail=500'` (the forward; on LAN use `http://<device-ip>:8443`).
  Full query and caveats: `docs/LOGGING.md`.
- **The in-app panel is not the log.** It renders basic (error/warn/info) lines
  only, capped and truncated (`LogPanelSpec`); the three on-disk files are
  authoritative.
- **Prompt/response payloads are opt-in**: they land in the payloads file only
  while "log prompt & response content" is enabled (which needs log level
  *Verbose*). Missing prompts are a toggle, not a bug.
- **A sudden cold re-prefill** logs `KV snapshot unusable — prompt prefix
  changed at token X …; full decode` at INFO. If that follows an interrupt or
  session reload, the client changed the prompt prefix (e.g. pi adding a
  system-prompt section on reload — `docs/ENGINE.md`); the model cannot reuse a
  partial hybrid state, so the full decode is expected.

Store fetched logs on the filesystem before analysing them (e.g.
`.superpowers/logs/<date>-<topic>/`), so a conclusion can be re-checked.

## Deploying a new build (LAN push, not a cable)

`scripts/upload-ipa.sh` (defaults to `http://127.0.0.1:8443`, the forward — pass `--url` only for LAN) downloads the latest green
`build.yml` artifact with `gh` and `PUT`s it to
`GET|PUT /v1/updates[/ipa?build=<sha>]`. The app stores it in
`Documents/updates/` (`LlamaServer-unsigned.ipa`, rotated
`LlamaServer-unsigned.prev.ipa`, `latest.json`); the user taps the `.ipa` in Files
and AltStore installs it in place (models survive). That tap needs
AltStore/SideStore already installed on the phone; with neither, the build goes
on over USB with iLoader (`Import IPA`, installs in place too) — see *Re-signing
and the memory entitlement* above. Full runbook: the
`upload-ipa` skill. A healthy run is ~15 s (artifact download ~11 s, 4 MB over
Wi-Fi <1 s). If the phone is unreachable the script fails in ~5 s instead of
hanging — foreground the app, since iOS suspends it in the background.

Two things to hold onto:

- **The routes exist only while a model is loaded** — they ride the inference
  listener (no second port, no second permission prompt). A build that cannot
  start a model cannot be replaced this way; pick a smaller model in the UI as
  the escape hatch.
- **Validation runs before any filesystem call** (`UpdateSpec.rejection`), so a
  refused upload — no `?build=`, over the 128 MB cap, no zip header — leaves both
  slots untouched. The cap is best-effort (Telegraph buffers the whole body
  before the handler runs; the real IPA is ~4 MB), and uploads are serialized by
  their own lock, never the inference queue.

AltStore never uninstalls the app; it installs over it. It deletes only *the file
it was handed*, and which file that is depends on the entry point (a deep-link
passes our URL → deleted; `UIDocumentPickerViewController(asCopy: true)` gives it
an Inbox copy → ours survives).

## Re-signing and the memory entitlement

The CI IPA is ad-hoc signed with `com.apple.developer.kernel.increased-memory-limit`
in `LC_CODE_SIGNATURE` (`scripts/package-ipa.sh`) — the place re-signers read
entitlements from. The install only gets the device's entitled tier if the
re-signer carries that entitlement into its own signature:

- **The capability lives on the App ID.** A signer only carries
  `increased-memory-limit` if the App ID's provisioning profile includes it, and
  the profile only includes what the App ID has enabled at Apple. iLoader
  (`nab138/iloader`, since 2.4.1), AltStore 2.2+ and Impactor
  (`claration/impactor`, archived 2026-12-04, still usable) enable it for free
  Apple IDs; Sideloadly does not (its custom-entitlement option is paid-only);
  SideStore does not.
- **Verified 2026-12-15:** iLoader (Windows build, 2.4.x) signed and installed
  this IPA on a free Apple ID, and the probe prints `entitlement present` —
  iLoader is the current one-tool path, and it needed no App ID helper.
- **i4 / 爱思助手 does not** (field report 2026-12-15: the sign succeeded, but the
  budget fell to ~3 GB, the base un-entitled tier) — its profile for the App ID
  has no such capability. Re-sign with iLoader (below) rather than adding a
  helper.
- **Stay-on-i4 fix (only if you will not switch signers):** sideload *iRAM+*
  (`NexSideloading/iRAM-Plus`, prebuilt `iRAM-Plus.ipa`) with the same Apple ID,
  sign in, pick this app's **explicit** App ID (a wildcard cannot take the
  capability) → *Add Increased Memory Limit*, then re-sign and reinstall the app
  (not a refresh). Force i4 to re-provision by deleting
  `C:\ProgramData\i4\i4tools\ipasign\adi` and `cnf` and re-adding the Apple ID.
  *GetMoreRam* does the same but publishes no IPA, so it needs a Mac to build.
  Not needed for iLoader, which turns the capability on itself. It takes one of
  a free account's three app slots; delete it afterwards. A paid Apple ID with
  *Increased Memory Limit* enabled on the App ID achieves the same and survives
  refreshes.
- **One-tool path (recommended): iLoader** — maintained replacement for
  Impactor. On Windows install iTunes (USB drivers), run
  `iloader-windows-x64.msi` (v2.4.5, Dec 2026), sign in with the same Apple ID,
  then **Import IPA** → `LlamaServer-unsigned.ipa`. Since 2.4.1 it requests
  `increased-memory-limit` by default; the IPA already carries the ad-hoc
  entitlement request, so there is no bundle-ID field to fill in. It signs and
  installs in place over the existing app (same bundle ID → `Documents/` and the
  models survive). Re-run it every 7 days on a free Apple ID.
  *AltLoad* (`mirazbakis/AltLoad`) is the on-device equivalent if there is no
  computer: it installs AltStore/SideStore and keeps Increased Memory Limit for
  IPAs it signs.
- **Impactor** does the same but is archived (no fixes after Dec 2026); use
  iLoader unless an existing install already works.

Verify on every install — the inference log at model load prints:

```
memory limit probe: base per-process limit … MB (kern.max_task_pmem), measured ceiling …B, increased-memory-limit entitlement present|ABSENT
```

and, when it is missing,
`increased-memory-limit entitlement appears MISSING: measured ceiling <n>B is below half of physical`.

An un-entitled install still works: the budget clamps to the base tier (~3 GB),
so the context gets smaller and benchmark numbers from that install are **not**
comparable to an entitled build. Re-sign with a tool that preserves the
entitlement before measuring.

## Saved server state (Save State button)

`port`, `contextSize`, `useMtp`, `useDeviceExpertCache`, `useExpertPrefetch`,
`useFullExpertBank`, `useLargePrefillBatch`, `useInMemorySnapshot`,
`kvCacheType`, `longContextYarn`, the selected model, and whether the server is
running are **not saved automatically**. Tap **Save State** in the Status
section to write them to `UserDefaults` (`llamaserver.launchState.v1`). On the
next launch that model and configuration are restored, and a server saved while
running starts automatically; changing settings without tapping Save State
leaves the previously saved state untouched. A fresh install (or no saved
state) uses the launch defaults (`262144`, `q8_0`, MTP off, in-memory snapshots
off, etc.).

Save State also writes a **manual prompt snapshot to disk** under the separate
`EngineConfigSpec.manualSnapshotKey` (always disk, even when the automatic
snapshot toggle is on). After a relaunch that manual snapshot is **not loaded
automatically**: tap **Load Saved Snapshot** in the Status section to restore
it into the active context (if the model is not loaded yet, the button starts
the saved model first). Automatic per-turn/checkpoint snapshots are controlled
by **Keep automatic snapshots in memory** in the Server section: on keeps them
in RAM and reserves memory in the context plan (no per-turn disk writes, lost
on relaunch); off keeps them on disk under `Application Support/PromptSnapshots/`.
**Session prefix anchors are always disk-backed** regardless of that toggle:
they are written once per new session, not per turn, and must survive a
relaunch to be useful.

The saved config keeps `EngineConfigSpec.promptSnapshotKey` stable across
relaunch so automatic disk snapshots, session anchors and manual snapshots
still match. A new session reuses the anchor when the saved token array is an
exact prefix of the new system/skills/tool prefix. The anchor is named by the
first 1,024 tokens and stops 256 tokens before the system-prefix tail, so a
small trailing change (for example pi adding/removing an MCP `connecting`
note) still hits: device 2026-12-20, 7,213 → 7,194 prefix tokens; the
6,957-token anchor is a valid prefix, pending device verification on the new
build. A change inside the 1,024-token head or before the saved
boundary still cold-prefills, and a conversation-length snapshot cannot be
partially trimmed on the hybrid model (watch for `KV session anchor hit/miss`,
`first request session prefix detected`, `KV snapshot unusable — prompt prefix
changed at token X` or `KV snapshot unusable — no snapshot to restore` at
INFO). `/compact` handling is a documented deferred TODO in `docs/ENGINE.md`,
not implemented yet.
After an upload, check the status footers / log engine block and tap Save State
before drawing conclusions from a log — e.g. a build that shows
`Context reduced to 160512 tokens by the device memory budget (requested 262144)`
with `KV cache q8_0` was simply started on defaults.

Measured: **KV q4_0 reaches 262,144** on this device; q8_0 clamps to ~160,512.

## On-device compliance

On-device compliance testing is not currently automated. Manual verification requires running the app directly on the device and checking logs / behavior.
