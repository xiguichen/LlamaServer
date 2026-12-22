# CI configuration

Read this when debugging CI, setting up runs, or understanding test & build jobs.

## CI runner & env

All jobs run on `xcode-27` (macOS 27 → iOS 27 SDK).

## Build & test

- CI triggers on `push` to `main` or `master`, and on `pull_request`.
- Manual runs: `workflow_dispatch` input `llama_tag` (default: `latest`; any fork release tag also works).

### Build job (tests + build)

A single `xcode-27` job: GitHub-hosted macOS runner acquisition has been
intermittent (15-minute queue timeouts), so one runner runs both the tests and
the build instead of requesting two macOS runners per push.

1. Checkout repo.
2. Select latest-stable Xcode.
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