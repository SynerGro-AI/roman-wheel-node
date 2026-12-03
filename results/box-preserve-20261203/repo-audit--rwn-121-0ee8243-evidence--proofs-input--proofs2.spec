# NAME FIX_COMMIT[@AT]|patch:FILE TEST   (roman-wheel-node 1.2.1, auditor re-verify items; run at the pushed head)
R1-separators a4ad077 tests/test_shadow_cli_input.py::test_stdin_claim_with_unicode_line_separators_is_one_claim
R2-stdin ebd9320 tests/test_shadow_cli_input.py::test_bad_stdin_is_a_clear_error
R2-claims ebd9320 tests/test_shadow_cli_input.py::test_bad_claims_file_is_a_clear_error
R2-corpus ebd9320 tests/test_shadow_cli_input.py::test_bad_corpus_file_is_a_clear_error
R2-unreadable ebd9320 tests/test_shadow_cli_input.py::test_unreadable_claims_file_is_a_clear_error
R3-api d153a8e tests/test_fit_input.py::test_deeply_nested_examples_line_is_a_fit_error
R3-cli d153a8e tests/test_fit_input.py::test_deeply_nested_examples_line_is_a_cli_usage_error
R4a-wording 9b1b785 tests/test_fit_input.py::test_too_few_examples_message_says_what_is_counted
R4b-malformed 86bfb63 tests/test_errors_reported.py::test_malformed_score_is_labelled_malformed_not_missing
R5-changelog c251052 tests/test_changelog.py::test_only_the_current_version_is_unreleased
R6b-refit patch:patches/r6b-refit-old-loader.diff tests/test_repo_data.py::test_shipped_policy_is_reproduced_by_the_fit_api
R6b-no-skip patch:patches/r6b-missing-data-skips.diff tests/test_repo_data.py::test_missing_data_fails_with_the_fetch_command
R6b-pins patch:patches/r6b-no-pin-check.diff tests/test_repo_data.py::test_tampered_or_stale_data_is_rejected
R7-hypothesis patch:patches/r7-optional-hypothesis.diff tests/test_test_deps.py::test_hypothesis_is_never_optional_in_tests
