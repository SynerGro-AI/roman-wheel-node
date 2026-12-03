# NAME FIX_COMMIT[@AT]|patch:FILE TEST   (roman-wheel-node 1.2.1, auditor re-verify items; run at the pushed head)
R1-separators a4ad077 tests/test_shadow_cli_input.py::test_stdin_claim_with_unicode_line_separators_is_one_claim
R2-stdin patch:patches/r2-old-inline-loading.diff tests/test_shadow_cli_input.py::test_bad_stdin_is_a_clear_error
R2-claims patch:patches/r2-old-inline-loading.diff tests/test_shadow_cli_input.py::test_bad_claims_file_is_a_clear_error
R2-corpus patch:patches/r2-old-inline-loading.diff tests/test_shadow_cli_input.py::test_bad_corpus_file_is_a_clear_error
R2-unreadable patch:patches/r2-old-inline-loading.diff tests/test_shadow_cli_input.py::test_unreadable_claims_file_is_a_clear_error
R3-api d153a8e tests/test_fit_input.py::test_deeply_nested_examples_line_is_a_fit_error
R3-cli d153a8e tests/test_fit_input.py::test_deeply_nested_examples_line_is_a_cli_usage_error
R4a-wording 9b1b785 tests/test_fit_input.py::test_too_few_examples_message_says_what_is_counted
R4b-malformed patch:patches/r4b-old-missing-label.diff tests/test_errors_reported.py::test_malformed_score_is_labelled_malformed_not_missing
R5-changelog c251052 tests/test_changelog.py::test_only_the_current_version_is_unreleased
R6b-refit patch:patches/r6b-refit-old-loader.diff tests/test_repo_data.py::test_shipped_policy_is_reproduced_by_the_fit_api
R6b-no-skip patch:patches/r6b-missing-data-skips.diff tests/test_repo_data.py::test_missing_data_fails_with_the_fetch_command
R6b-pins patch:patches/r6b-no-pin-check.diff tests/test_repo_data.py::test_tampered_or_stale_data_is_rejected
R7-hypothesis patch:patches/r7-optional-hypothesis.diff tests/test_test_deps.py::test_hypothesis_is_never_optional_in_tests
# R2 and R4b: since 0f37aac the R10/R11 and R9 commits touch the same lines, so the filtered reverse of ebd9320/86bfb63
# conflicts; these patches put the pre-fix code back at the head instead (r2: inline json.loads loading; r4b: old missing_source label)
# auditor 0ee8243 re-verify blocking items (head after 0f37aac)
R9-overflow ac7e9fe tests/test_errors_reported.py::test_out_of_range_score_fails_closed_not_raises
R10-closed-stdin 68e1826 tests/test_shadow_cli_input.py::test_closed_stdin_is_a_clear_error
# R11: since 6eaf473 the CHANGELOG lines next to 31cbfb0's CHANGELOG hunk changed, so its filtered reverse conflicts;
# this patch is 31cbfb0's shadow.py hunks reversed (the pre-fix code), CHANGELOG left as is
R11-surrogate-stdin patch:patches/r11-no-surrogate-check.diff tests/test_shadow_cli_input.py::test_bad_stdin_is_a_clear_error
R11-surrogate-claims patch:patches/r11-no-surrogate-check.diff tests/test_shadow_cli_input.py::test_bad_claims_file_is_a_clear_error
R11-surrogate-corpus patch:patches/r11-no-surrogate-check.diff tests/test_shadow_cli_input.py::test_bad_corpus_file_is_a_clear_error
R12-readme c3682ff tests/test_repo_manifest_check.py::test_readme_gives_the_command_its_output_and_exit_codes
R12-bad-cache c3682ff tests/test_repo_manifest_check.py::test_unreadable_or_malformed_cache_exits_2
