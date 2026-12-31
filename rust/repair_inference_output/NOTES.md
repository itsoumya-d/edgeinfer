# Notes: repair_inference_output

Verifies inference outputs against a five-check rubric and applies bounded mechanical repairs while escalating non-mechanical faults for human review, matching `src/verify-repair.ts:repairInferenceOutput`.

## Design decisions

1. **Zero external dependencies with an insertion-ordered `JsonValue` enum**: Using `Vec<(String, JsonValue)>` keeps the crate pure Rust standard library while emitting deterministic compact JSONL strings in `ledgerLines` matching `JSON.stringify`.
2. **Checked `i64` arithmetic for scores and round counters**: Check weights, thresholds, totals, and round increments use `checked_add`, returning `RepairError::ArithmeticOverflow` instead of wrapping or panicking.
3. **Stable descending sort and explicit mechanical vs human split**: Rust's `sort_by` preserves relative order on tied scores just like modern JavaScript, and non-mechanical issues (`EMPTY_MODEL`, `ZERO_SCORE_SUM`, `DEGENERATE_BBOX`, `INVALID_TOKEN_ID`) are never guessed and always set `requiresHumanReview`.

## Interviewer questions

1. Q: Why clamp `max_rounds` to `1..=3`?
   A: Bounded iterations guarantee termination even when a repair step produces a partial improvement, matching the contract in `src/verify-repair.ts`.
2. Q: How does `clean_text` handle Unicode and control characters?
   A: It strips ASCII control characters (`0x00..=0x1F` and `0x7F`) and trims outer whitespace while preserving multi-byte UTF-8 characters such as CJK text and emoji.
3. Q: What happens when a detection bounding box has zero area after clamping?
   A: `evaluate_bboxes` emits a non-mechanical `DEGENERATE_BBOX` issue so the repair loop leaves the coordinates untouched and routes the record for human review.
