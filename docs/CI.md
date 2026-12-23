# CI configuration

Read this when debugging CI, setting up runs, or understanding test & build jobs.

## CI runner & env

Primary runner is `xcode-27` (macOS 27 → iOS 27 SDK). GitHub-hosted
`xcode-27` capacity is intermittent (15-minute acquisition timeouts), so the
workflow also has a `macos-latest` fallback runner label:

- `build` runs on `xcode-27`. On manual `workflow_dispatch` you can pick
  `runner: macos-latest` to skip the `xcode-27` queue entirely.
- `build-fallback` runs on `macos-latest` if `build` fails or is cancelled
  (including a runner-acquisition timeout). It reuses the same steps through
  `.github/actions/build-ios/action.yml`.

Xcode selection in the shared action checks for an installed Xcode 27
(`/Applications/Xcode_27*.app`). If found it selects the latest stable 27.x
via `maxim-lobanov/setup-xcode`; if not found it warns and selects the latest
stable Xcode on that image. GitHub's `xcode-27` image is macOS 27 with Xcode
27 only; `macos-latest` currently maps to macOS 26 / Xcode 26.6. `setup-xcode`
can only switch between **preinstalled** Xcodes, so it cannot install Xcode 27
on `macos-latest` without an Apple ID download (`xcodes`/`sinoru/actions-setup-xcode`).

## Build & test

- CI triggers on `push` to `main` or `master`, on `pull_request`, and manual `workflow_dispatch`.
- Manual runs: `workflow_dispatch` inputs `runner` (default `xcode-27`; choose `macos-latest` to bypass the queue) and `llama_tag` (default `b13146`; `latest` or any fork release tag also works).

### Build job (tests + build)

One runner runs both the tests and the build instead of requesting two macOS
runners per push; the fallback job repeats the same sequence if the primary
runner is unavailable.

1. Checkout repo.
2. Select Xcode 27 when installed, otherwise latest-stable Xcode (with warning).
3. Install `xcodegen` via `brew`.
4. Resolve the llama.cpp release tag (`latest` → the fork's `VERSION` asset).
5. Cache `vendor/llama.xcframework` keyed by resolved tag + `fetch-llama-xcframework.sh` hash.
6. Fetch if miss.
7. Run `xcodegen generate` (project defined in `project.yml`; never edit `.xcodeproj` directly).
8. `xcodebuild test`:
   - `-project LlamaServer.xcodeproj`
   - `-scheme LlamaServerTests`
   - `-sdk iphonesimulator`
   - `-destination 'platform=iOS Simulator,name=iPhone 17'`
   - `-derivedDataPath build`
   - `CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO ONLY_ACTIVE_ARCH=NO`
9. `xcodebuild -resolvePackageDependencies`.
10. Build Release for `iphoneos`, unsigned (`CODE_SIGNING_ALLOWED=NO`).
11. Package with `scripts/package-ipa.sh` (ad-hoc signature + entitlements).
12. Upload artifact `LlamaServer-unsigned-ipa`.

The tests must pass before the build steps run.

## CI notes

- **No `Package.swift`.** Project is defined in `project.yml` (XcodeGen). Always edit `project.yml`; CI regenerates it and it is never committed.
- `vendor/llama.xcframework` is prebuilt, fetched by `bash scripts/fetch-llama-xcframework.sh` from the `xiguichen/llama.cpp` fork's latest release (or a tag via `LLAMA_TAG`). There is no local llama.cpp compilation.
- The framework download is cached across runs by release tag + script hash.

## Local development

Local machine is CLT-only (no XCTest). `bash scripts/check-swift.sh` runs
`swiftc -parse` over `Sources/App/*.swift` (syntax only, ~10 s; pass files for a
~2 s check). `bash scripts/install-hooks.sh` makes the pre-commit hook enforce
it. `xcodegen generate` still validates `project.yml`. CI runs the build and the
unit tests.

## Inspecting a run

Use the authenticated `gh` CLI — never `curl` the GitHub API (it returns 404
without auth):

```bash
bash scripts/ci-wait.sh <run-id>   # wait; prints the failed log on failure
bash scripts/ci-logs.sh <run-id>   # failed log only
```

Both default to the latest `build.yml` run on `main` when the id is omitted.