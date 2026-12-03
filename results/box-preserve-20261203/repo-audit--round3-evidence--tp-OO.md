| case (python3 -OO) | exit | expected | message |
|---|---|---|---|
| clean | 0 | 0 | all vectors match |
| remove bad_small_order_key.bin | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack/bad_small_order_key.bin: missing |
| remove bad_noncanonical_s.bin | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack/bad_noncanonical_s.bin: missing |
| remove bad_created_not_whole_day.bin | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack/bad_created_not_whole_day.bin: missing |
| flip byte 100 of bad_small_order_key.bin | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack/bad_small_order_key.bin: differs from a fresh computation |
| flip last byte of bad_noncanonical_s.bin | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack/bad_noncanonical_s.bin: differs from a fresh computation |
| flip created byte of bad_created_not_whole_day.bin | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack/bad_created_not_whole_day.bin: differs from a fresh computation |
| extra file in fixture dir | 1 | 1 | FAIL: <tmp>/tests/fixtures/lesson_pack: files not in the vector table: stray.bin |
| script: drop the small-order key check | 1 | 1 | FAIL: bad_small_order_key.bin: verify gave ok, expected small_order_key |
| script: drop the S < L check | 1 | 1 | FAIL: bad_noncanonical_s.bin: verify gave signature, expected noncanonical_s |
| script: drop the created check | 1 | 1 | FAIL: bad_created_not_whole_day.bin: verify gave ok, expected created |
| revert proof: extra-file check dropped + stray.bin (old behaviour passes silently) | 0 | 0 | all vectors match |
| doc: pack domain count 25 -> 26 | 1 | 1 | FAIL: <tmp>/docs/LESSON_PACK.md: missing the exact domain count '`seraphina/lesson-pack/v1\0`: 25 bytes including the trailing NUL' |
| doc: beacon domain count 24 -> 25 | 1 | 1 | FAIL: <tmp>/docs/LESSON_PACK.md: missing the exact domain count '`seraphina/lan-beacon/v1\0`: 24 bytes including the trailing NUL' |
| doc: challenge domain count 27 -> 26 | 1 | 1 | FAIL: <tmp>/docs/LESSON_PACK.md: missing the exact domain count '`seraphina/lan-challenge/v1\0`: 27 bytes including the trailing NUL' |
| doc: wrong expected result for small-order row | 1 | 1 | FAIL: <tmp>/docs/LESSON_PACK.md: row for bad_small_order_key.bin says 'signature', computed 'small_order_key' |
| doc: drop the noncanonical_s table row | 1 | 1 | FAIL: <tmp>/docs/LESSON_PACK.md: test-value table lists ['a_seq1.bin', 'a_seq2.bin', 'b_seq1.bin', 'bad_created_not_whole_day.bin', 'bad_flipped_byte. |
| doc: rwn local size 2,545 -> 2,546 | 1 | 1 | FAIL: <tmp>/docs/LESSON_PACK.md: missing the computed revision 2 size '2,545 bytes for `local`' |
