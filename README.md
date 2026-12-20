# LlamaServer (iOS)

Run a local LLM on your iPhone and serve it to your LAN over an **OpenAI-compatible
HTTP API**. Built around [llama.cpp](https://github.com/xiguichen/llama.cpp) (fork).

- **No Mac required to build.** The app is built in **GitHub Actions** on a macOS
  runner and produces an **unsigned `.ipa`**.
- **No Apple Developer account / no code signing in CI.** Re-signing happens later
  with a sideloading tool (iLoader, AltStore, Sideloadly, ESign, etc.).
- **UI** to pick a `.gguf` model, set port/context size, and **Start/Stop** the server.
- **HTTP** server reachable from other machines on the same network (no cert hassle).

> Status: **builds in CI** (unsigned IPA) and **runs on a real device** — it serves
> streaming chat completions and tool calls from a GGUF model, and can hand its own
> logs back over HTTP for debugging
> (see [Getting the logs off the device](#getting-the-logs-off-the-device)).

---

## How it works

iOS sandboxes apps and does **not** allow launching a separate server *binary*
(no `fork`/`exec` of arbitrary executables). So instead of running the `llama-server`
executable, this app:

1. **Links llama.cpp as a framework** (`llama.xcframework`) directly into the app.
   The framework is a **prebuilt** artifact downloaded from the
   [xiguichen/llama.cpp](https://github.com/xiguichen/llama.cpp) fork's releases
   (no local compilation).
2. Runs an **in-process HTTP server** ([Telegraph](https://github.com/Building42/Telegraph))
   that wraps llama inference and exposes the OpenAI API.

The UI "Start/Stop" controls loading the model + starting/stopping that embedded server.

### API endpoints

| Method | Path                    | Description                          |
|--------|-------------------------|--------------------------------------|
| GET    | `/health`               | `{"status":"ok"}`                    |
| GET    | `/v1/models`            | Lists the loaded model               |
| POST   | `/v1/chat/completions`  | OpenAI chat completion (streaming + non-streaming) |
| POST   | `/v1/completions`       | OpenAI text completion (raw prompt, no chat template) |
| GET    | `/logs`                 | The on-device log files, for troubleshooting (see below) |
| GET    | `/v1/updates`           | Which IPA builds are stored on the phone, and when |
| PUT    | `/v1/updates/ipa`       | Store the request body as the current build (`?build=<sha>`) |

Example from another machine on the network:

```bash
curl http://<iphone-ip>:8443/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

### Getting the logs off the device

The app writes three rotating files (server, engine, request payloads) into its
Documents directory. Besides **Files → On My iPhone → LlamaServer** and the in-app
**Share** button, the *running server* serves them over HTTP — which is how to get
them when the phone isn't in your hands (e.g. an agent or a script doing the
debugging):

```bash
curl 'http://<iphone-ip>:8443/logs'                           # all three files, whole
curl 'http://<iphone-ip>:8443/logs?name=inference&tail=500'    # last 500 lines of the engine log
curl 'http://<iphone-ip>:8443/logs?backups=0&format=json'      # skip the rotated *.1.log, JSON
```

| Query      | Values                                          | Default | Meaning |
|------------|-------------------------------------------------|---------|---------|
| `name`     | `server`, `inference`, `payloads`, `all` (comma-separated) | `all`   | which files |
| `tail`     | integer                                         | whole file | lines kept per file, from the end |
| `backups`  | `0`/`false`/`no` to exclude                     | included | the single rolled-over `*.1.log` (the file rotates at 1 MB) |
| `format`   | `text`, `json`                                  | `text`  | plain text with `===== name =====` headers, or a JSON array |

Notes for whoever reads this at 2 a.m.:

- The **payloads** file holds full request bodies, prompts and responses — but only
  while **"Log prompt & response content"** is enabled in the app (it needs log
  level *Verbose* too, as the toggle is disabled otherwise). If prompts are missing,
  that's why.
- A `GET /logs` request is itself logged (one line, in the server file).
- The endpoint has no auth, like the rest of the API: it returns whatever the files
  hold, so anyone on the LAN can read it. With payload logging on, that includes
  your prompts. Only expose the server on a network you trust (see [Caveats](#caveats)).

### Pushing a new build onto the phone

The same server that hands out logs can take a new build in: it stores the uploaded
IPA in its Documents directory (`updates/`), which the Files app shows, so you can
install it by tapping it — no cable, no AirDrop, no re-download from a Mac.

```bash
scripts/upload-ipa.sh --url http://<iphone-ip>:8443                      # latest green CI build
scripts/upload-ipa.sh --url http://<iphone-ip>:8443 --file path/to.ipa   # a local build
```

The script downloads the `LlamaServer-unsigned-ipa` artifact with `gh`, checks it is
a real IPA, and PUTs it. Then, on the phone:

1. **Files → On My iPhone → LlamaServer → updates**.
2. Tap **`LlamaServer-unsigned.ipa`** → AltStore installs it **in place**, so your
   models stay. (This tap needs AltStore Classic 2.2+ installed; it is also what
   keeps the memory entitlement. Without AltStore, install the same file over USB
   with iLoader.)

Details worth knowing:

- **The build id is not in the file name.** Files sorts by name, so the newest build
  always sits at `LlamaServer-unsigned.ipa`; `GET /v1/updates` (and `latest.json` on
  the phone) tell you which build that is.
- **One rollback slot.** Each upload rotates the build it replaces to
  `LlamaServer-unsigned.prev.ipa` — tap that one to go back.
- **These routes exist only while the server runs**, and the server only starts
  after a model loads. If a build will not start a model, this path cannot reach the
  phone; install once over USB with iLoader instead.
- **No auth, 128 MB cap** — same trust model as the rest of the API.

---

## Repository layout

```
project.yml                       XcodeGen spec (the .xcodeproj is generated in CI)
Sources/App/
  LlamaServerApp.swift            App entry point
  ContentView.swift               SwiftUI UI (models list, import, download, start/stop)
  ServerViewModel.swift           UI <-> engine/server glue
  ModelStore.swift                Model library (Documents/models + linked external originals)
  ModelImportSpec.swift           Pure path/name rules for no-copy local imports
  ModelDownloader.swift           URL download to disk with live progress
  LlamaInference.swift            llama.cpp C API wrapper (load/tokenize/generate)
  LlamaHTTPServer.swift           HTTP server + OpenAI routes (Telegraph)
  OpenAIModels.swift              Codable request/response types
  NetworkInfo.swift               LAN IPv4 discovery
  Info.plist                      App metadata + file sharing + local-network usage
scripts/
  fetch-llama-xcframework.sh      Downloads the fork's prebuilt llama.xcframework -> vendor/
  package-ipa.sh                  Wraps the .app into an unsigned .ipa
  upload-ipa.sh                   Pushes the latest CI .ipa onto the phone (Files -> tap -> AltStore)
.github/workflows/build.yml       CI: build -> unsigned .ipa artifact
```

---

## Build it (GitHub Actions)

1. Push this repo to GitHub.
2. Go to **Actions → "Build unsigned IPA" → Run workflow** (or just push to `main`).
   - Optionally set the `llama.cpp` tag (defaults to `latest`). Use a release tag
     from the [fork's releases](https://github.com/xiguichen/llama.cpp/releases),
     or `latest` to follow the newest one.
3. When it finishes, download the **`LlamaServer-unsigned-ipa`** artifact. It
   contains `LlamaServer-unsigned.ipa`.

Download the latest build directly:

```bash
# Using GitHub CLI (requires gh installed)
RUN_ID=$(gh run list --workflow build.yml --limit 1 --json databaseId --jq '.[0].databaseId')
gh run download "$RUN_ID" -n "LlamaServer-unsigned-ipa" -D ~/Downloads

# Or using curl (requires GitHub personal access token)
curl -L "https://github.com/xiguichen/LlamaServer/actions/artifacts/$RUN_ID/download" \
  -H "Authorization: Bearer <GH_TOKEN>" \
  -o ~/Downloads/LlamaServer-unsigned.ipa
```

The pipeline:
`fetch prebuilt llama.xcframework` → `xcodegen generate` →
`xcodebuild (CODE_SIGNING_ALLOWED=NO)` → `package Payload/ → .ipa` → upload artifact.

> The prebuilt framework is **downloaded, not compiled** — and cached across runs.
> No part of the build compiles llama.cpp from source.

---

## Install on your iPhone (no paid account)

The `.ipa` is **unsigned**; sign + install it with any tool that keeps the
`increased-memory-limit` entitlement. Only those get the device's larger memory
tier; a signer that drops it clamps the app to the ~3 GB base budget, and the
inference log then prints `entitlement ABSENT`.

- **[iLoader](https://github.com/nab138/iloader/releases)** (Windows/macOS/Linux)
  — recommended, and the maintained replacement for Impactor. Install iTunes for
  the USB drivers, sign in with your free Apple ID, **Import IPA**, pick
  `LlamaServer-unsigned.ipa`. Since 2.4.1 it enables Increased Memory Limit on
  the App ID by default, then signs and installs in place over the existing build
  (same bundle ID → models survive). Verified on device 2026-12-15.
- **[AltStore Classic 2.2+](https://altstore.io/)** — also keeps the entitlement,
  and is the only tool that can install a `.ipa` tapped in the Files app (the
  [LAN self-upgrade](#pushing-a-new-build-onto-the-phone) path). Needs a
  computer running AltServer on the same Wi-Fi.
- **Sideloadly / i4 (爱思助手) do not** carry the entitlement on a free Apple ID —
  the install still works, just with the base memory budget.
- **ESign / TrollStore** (device/iOS-version dependent).

A free Apple ID signature expires after 7 days; re-install to renew, and always
install **over** the app — uninstalling deletes `Documents/`, models included.

After install — three ways to add a model, then run it:

1. **Add a `.gguf` model** (any of):
   - **Download from URL**: paste a direct `.gguf` link (e.g. a Hugging Face
     `…/resolve/main/model.gguf`) into the *Download from URL* field and tap
     **Download** — progress is shown live.
   - **Import**: tap **Import** (Models section) to add a `.gguf` from Files /
     iCloud. A model already on this iPhone is used without duplicating it: a
     file in the app's own container (dropped into On My iPhone → **LlamaServer**)
     is moved into `Documents/models`; a file elsewhere is linked in place with a
     security-scoped bookmark. Only a renamed split shard falls back to a copy so
     llama.cpp can give it its canonical shard name.
   - **Files app / Finder**: drop a `.gguf` into On My iPhone → **LlamaServer**,
     then Import it (the original file is moved into `Documents/models`).
2. **Pick a model** from the **Models** list (tap to select; swipe to delete).
   Downloaded and app-local models live in `Documents/models`; linked imports
   stay at their original location, with their bookmarks in
   `Library/Application Support/ModelReferences/references.json`. Deleting a
   linked model removes the library link only, not the original file.
3. Set a port (default `8443`) and tap **Start Server**.
4. The UI shows the endpoint, e.g. `http://192.168.1.50:8443`. Point your OpenAI
   client there (plain HTTP — no certificate needed).

> Use small, quantized models (e.g. 1B–3B, `Q4_K_M`) — phones are RAM-limited.

---

## Build locally (only if you have a Mac)

```bash
brew install xcodegen
bash scripts/fetch-llama-xcframework.sh     # downloads vendor/llama.xcframework
xcodegen generate
open LlamaServer.xcodeproj
```

> `fetch-llama-xcframework.sh` only needs `curl` + `unzip`, so you can even run it
> on Windows/Git-Bash to pre-populate `vendor/` — no Mac or compiler required for
> that step.

---

## Caveats

The project **builds green** in CI and produces a valid unsigned IPA, and it has been
verified running on a real device. Remaining caveats:

1. **Runtime can only be exercised on hardware.** CI builds the app and unit-tests the
   pure logic (parsing, prompt shaping, specs), but loading a model and serving
   inference happens on a real device — nothing in the pipeline simulates that, so
   device behaviour has to be checked by installing a build and reading its logs
   ([over HTTP](#getting-the-logs-off-the-device) or in the app).
2. **llama.cpp API drift.** `Sources/App/LlamaInference.swift` is written against the
   fork's C API. If you change `LLAMA_TAG` in
   `scripts/fetch-llama-xcframework.sh` and the build fails, adjust that file.
3. **Plain HTTP.** The server has no TLS — only expose it on trusted local networks.
4. **`UIBackgroundModes: audio`** is a placeholder to reduce suspension; iOS still
   limits background networking. Keep the app foregrounded for reliable serving.

## Roadmap / TODO

- [x] Model library: list / select / import / **download from URL**.
- [x] Streaming responses (SSE) for `/v1/chat/completions`.
- [ ] Persist the last-used model and settings.
- [x] Consume the iOS fork's prebuilt `llama.xcframework` (`LLAMA_TAG=latest`).
- [ ] Optional bearer-token auth for the API.
