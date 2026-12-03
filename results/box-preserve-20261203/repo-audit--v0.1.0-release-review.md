# v0.1.0 release docs review (Auditor), Sat Oct 24, 2026 (America/Edmonton)

Reviewed: /workspace/v1/release/v0.1.0-NOTES.md, BUILD-WINDOWS.md, evidence/.
Candidate: main 340e025 + #10 64a12c9 + #11 e69e962 + restore 1751809 (all ancestors of 1751809, checked).
Method: read-only, using git show/git grep and /tmp/chk_notes.py. No build, no cargo, worktree untouched.

## Verdict: CHANGES REQUIRED (docs). Tagging is also blocked by the unnamed `test default` failure in `--bin ui`
(G1 log_tail, gate_rust-1751809.txt:74, shows `error: test failed, to rerun pass --bin ui` with no test name). The restore re-verify executor owns that one.

## What checks out
- Every test name cited exists at 1751809 (`git grep "fn <name>"`) and is in the compiled-test lists. The exceptions are `media_foundation_reads_frames_from_a_real_camera` and `this_exe_does_not_import_the_vc_runtime`, which are Windows/MSVC-only and labelled that way.
- The "M1 to M3, on main" tests all exist at 340e025. The PR #10 tests exist at 64a12c9.
- G1 figures match gate_rust-1751809.txt (397/1, 398/0/13i, wine 378/0/28i, no-default 206). G2 matches obs-cleanup-verification.md Round 3 (195 lib, 154/0/11 ui, READY).
- Cross-build logs: sizes and sha256 match. e69e962 with no features builds no exe (reproduced). pe-imports shows Subsystem 2 and only Windows DLLs (mf*.dll only at 1751809).
- Code facts are right:
  - Cargo.toml: 0.1.0, MSRV 1.88, GPL-2.0+. `default=[]` at e69e962 and `["ui"]` at 1751809. One bin, `ui`.
  - `.cargo/config.toml` sets +crt-static for MSVC only. main.rs:11 is GUI subsystem. main.rs:3245 env-wins message.
  - output.rs:209 FFMPEG_HELP, :513 libx264. MAX_DELAY_SEC=300. Cred target `SeraphinaStudio/xai_api_key`. %APPDATA%\SeraphinaStudio\logs.
  - Commits 1628fb7, ed6f398, 913168f, 631553a are in 1751809. ring 0.17.14.
- The VC-runtime command `cargo test --release --locked --lib this_exe_does_not_import_the_vc_runtime` is correct: `readme_check` is a `#[cfg(test)]` lib module, and the test is `cfg(all(windows, target_env="msvc"))`.
- Branch B (`chore/v1-cleanup` + `--features ui`) is right and matches the e69e962 README.
- Labelled planned: B4/B5, R1, M4b, local learner, C7 (5f25727), E7 (cc30ce4), website.
- Labelled needs-Windows-check: MSVC, webcam, mic, ddagrab, delayed stream, Credential Manager.
- No secret values. Key examples are placeholders. No sim/random claims ("simulation" only means the physics engine).

## Fix list, for Grok Bot to just fix
1. **v0.1.0-NOTES.md:122.** The physics evidence path `/workspace/physics-validation/results_baseline.md` does not exist; the real one is `/workspace/physval-wt/results_baseline.md` (head 4dababc). The tally also leaves out INFO 1.
2. **v0.1.0-NOTES.md:31.** "206" and "209" are file line counts. The compiled tests are 204 ui and 207 lib, which adds up to G1's 398+13=411.
3. **v0.1.0-NOTES.md:114, BUILD-WINDOWS.md:18, :31.** `release.yml` is not in the repo at 1751809 (.github/workflows has only ci.yml and grok-review.yml). It exists only as /workspace/v1/release/release.yml. Label it "planned release workflow (not in repo)" and remove the box path. The same unbacked claim is in the repo: README.md:327-330 ("and the release zip") and src/readme_check.rs:637 ("release.yml"). Label both planned.
4. **BUILD-WINDOWS.md:185, :194.** These cite `NOTES.md` "Cutting v0.2.0" and "Expected runtime". That file is box-only (/workspace/v1/release/NOTES.md) and not in the repo. Put the text inline or drop it. A Windows user from GitHub can't follow those steps.
5. **v0.1.0-NOTES.md:4, 12, 21-34, 122.** The public notes cite box paths (/workspace/..., evidence/). Before publishing, replace them with commit SHAs plus a reproducible command, or move them to an internal appendix.
6. **BUILD-WINDOWS.md:101 and README.md:325.** "up to four folders above the exe" is wrong. resolve_asset (main.rs:54-75) checks the exe's own folder plus three above it, as its own doc comment says. Change both to "three".
7. **BUILD-WINDOWS.md:34.** "(section 6)" should be section 7.
8. **BUILD-WINDOWS.md:198.** Add the expected result: `1 passed`. `0 passed; N filtered out` means a non-MSVC toolchain. Without that line, a GNU build passes silently, which breaks the no-silent-paths rule.
9. **v0.1.0-NOTES.md:98.** `blocked_camera_access_is_rechecked_on_a_timer_and_on_focus` is in `output::tests` (output.rs:2843), not `camera::tests`. Prefix it.
10. **v0.1.0-NOTES.md:80.** `live_xai_smoke_test` first appears at e69e962 (#11), not #10. Small attribution fix.
11. **README.md:184 (also e69e962 README.md:182).** "read from the environment only" contradicts the code (secrets.rs CredWriteW, main.rs:3226-3284 Settings Save/Test/Forget) and README.md:308-310 ("you can also add the key in Settings"). Fix in the repo before tagging. This is a doc bug, not a decision.
12. **README.md:381 (also e69e962 README.md:257).** "AI agent (mock provider)" should read "scripted test provider", to match NOTES:71 and the user's no-mock rule.

## True user decisions (one card)
A. **The version.** These notes say v0.1.0. README.md:507-514 and PLAN.md ("v0.2.0 release: Fri Nov 6, 2026") have no v0.1.0 at all. If v0.1.0 ships now, add a dated v0.1.0 row to README Planned and PLAN.md, and update the TARGET_DATES test (5c38cdc).
B. **Restore branch in v0.1.0.** It needs push approval for 1751809 (bundle it with fb4b479) after my re-verify clears the `--bin ui` failure.
C. **A prebuilt zip, or source-only?** Only a GNU exe exists. No MSVC build has run, and Actions is billing-locked. A GNU zip would make packaging/windows/README.txt:7 ("Built with x86_64-pc-windows-msvc ... static CRT") false. Recommendation: source-only v0.1.0 for now.
D. **Merge and tag order approval** (#10, then #11, then restore, then tag).

Not user decisions: Grok Bot's Q2 (MSVC is already README's recommended toolchain, so keep it), Q5 (fix 11) and Q6 (re-verify).
