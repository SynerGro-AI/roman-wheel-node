# NAME FIX_COMMIT TEST   (roman-wheel-node 1.2.1; run against the pushed head)
B1-locale b427193 tests/test_encoding.py::test_non_ascii_claims_survive_a_non_utf8_locale
B1-scan b427193 tests/test_encoding.py::test_package_has_no_locale_dependent_text_io
B2-stderr 107d194 tests/test_errors_reported.py::test_unwritable_error_log_is_reported_on_stderr
B3-nli2 a13c7b8 tests/test_errors_reported.py::test_unloadable_nli2_model_is_named_not_keyerror
B3-nli a13c7b8 tests/test_errors_reported.py::test_unloadable_onnx_nli_model_is_named
B3-unconfigured a13c7b8 tests/test_errors_reported.py::test_profile_source_never_configured_is_reported
F1-cli-folds1 91d4717 tests/test_fit_cli_errors.py::test_cli_folds_below_two_is_a_usage_error[1]
F2-api-folds 91d4717 tests/test_fit_cli_errors.py::test_api_rejects_folds_below_two[1]
F3-per-fold 91d4717 tests/test_fit_cli_errors.py::test_every_fold_needs_both_classes
F3-cli-per-fold 91d4717 tests/test_fit_cli_errors.py::test_cli_per_fold_failure_is_clean
F4-bad-json 91d4717 tests/test_fit_cli_errors.py::test_cli_bad_examples_file_is_a_clean_error
F4-missing-nonutf8 91d4717 tests/test_fit_cli_errors.py::test_cli_missing_or_non_utf8_examples_file_is_a_clean_error
F4-unwritable-out 91d4717 tests/test_fit_cli_errors.py::test_cli_unwritable_output_is_a_clean_error
