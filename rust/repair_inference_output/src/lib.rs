//! Rubric-driven verification and bounded mechanical repair for inference outputs. The Rust version of `repairInferenceOutput` in `src/verify-repair.ts`.
#![forbid(unsafe_code)]

use std::fmt;

/// Dynamic JSON value representation using only the Rust standard library.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object preserving insertion order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Looks up a field on an object by key.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Sets or inserts a field on an object by key.
    pub fn set(&mut self, key: &str, value: JsonValue) {
        if let Self::Object(entries) = self {
            if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| k == key) {
                *slot = value;
            } else {
                entries.push((key.to_string(), value));
            }
        }
    }

    /// Returns the inner string slice if this value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the inner finite number if this value is a number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    /// Returns the inner slice if this value is an array.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner vector if this value is an array.
    pub fn as_array_mut(&mut self) -> Option<&mut Vec<JsonValue>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Formats this value as compact JSON matching `JSON.stringify`.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out);
        out
    }
}

/// Errors returned when an inference record or rubric cannot be processed safely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepairError {
    /// The input record or rubric is not a valid JSON object.
    InvalidInput(String),
    /// An integer score or round counter overflowed `i64`.
    ArithmeticOverflow,
}

impl fmt::Display for RepairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "{msg}"),
            Self::ArithmeticOverflow => write!(f, "integer arithmetic overflow"),
        }
    }
}

impl std::error::Error for RepairError {}

/// Specification for a single rubric check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RubricCheckSpec {
    /// Identifier of the rubric check.
    pub id: String,
    /// Maximum points awarded when this check passes.
    pub weight: i64,
    /// Minimum points required for this check to pass.
    pub threshold: i64,
    /// Human-readable description of the check.
    pub description: String,
}

/// Rubric governing verification scoring and repair round caps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferenceRubric {
    /// Schema version of the rubric.
    pub version: i64,
    /// Minimum total score required to pass.
    pub pass_threshold: i64,
    /// Maximum repair iterations permitted.
    pub max_rounds: i64,
    /// Ordered list of rubric checks.
    pub checks: Vec<RubricCheckSpec>,
}

/// Single verification issue emitted by rubric evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationIssue {
    /// Check identifier that produced the issue.
    pub check_id: String,
    /// Stable machine-readable issue code.
    pub code: String,
    /// Dotted field path of the offending value.
    pub field: String,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Whether the issue can be repaired mechanically.
    pub mechanical: bool,
}

/// Score earned by one rubric check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckScore {
    /// Check identifier.
    pub id: String,
    /// Maximum possible score.
    pub weight: i64,
    /// Minimum passing score.
    pub threshold: i64,
    /// Points actually earned.
    pub earned: i64,
    /// Whether this check passed.
    pub passed: bool,
}

/// Result of running rubric verification on an inference record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyResult {
    /// Identifier of the verified record (`"unnamed"` if omitted).
    pub record_id: String,
    /// Total score earned.
    pub score: i64,
    /// Minimum passing total score.
    pub pass_threshold: i64,
    /// Whether overall score and per-check thresholds passed.
    pub passed: bool,
    /// Per-check score breakdown.
    pub check_results: Vec<CheckScore>,
    /// All issues found during verification.
    pub issues: Vec<VerificationIssue>,
}

/// One round recorded in the repair audit ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepairLedgerEntry {
    /// Identifier of the record being repaired.
    pub record_id: String,
    /// 1-based round number.
    pub round: i64,
    /// Score before this round's fixes.
    pub score_before: i64,
    /// Score after this round's fixes.
    pub score_after: i64,
    /// Whether verification passed after this round.
    pub passed: bool,
    /// Descriptions of mechanical fixes applied in this round.
    pub fixes_applied: Vec<String>,
    /// Remaining non-mechanical issues requiring human review.
    pub human_report: Vec<String>,
}

/// Full output returned by [`repair_inference_output`].
#[derive(Debug, Clone, PartialEq)]
pub struct RepairResult {
    /// Final (possibly repaired) inference record JSON object.
    pub record: JsonValue,
    /// Verification result before any repairs.
    pub initial_result: VerifyResult,
    /// Verification result after repairs completed.
    pub final_result: VerifyResult,
    /// Whether the final verification passed.
    pub passed: bool,
    /// Number of repair rounds executed.
    pub rounds: i64,
    /// Structured audit entries for each round executed.
    pub ledger: Vec<RepairLedgerEntry>,
    /// Compact JSONL serialization of each ledger entry.
    pub ledger_lines: Vec<String>,
    /// Human-review messages for unresolved non-mechanical issues.
    pub human_report: Vec<String>,
    /// Whether human review is required after repair.
    pub requires_human_review: bool,
}

impl RepairResult {
    /// Converts this result to a [`JsonValue`] matching the TypeScript `RepairResult` schema.
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("record".to_string(), self.record.clone()),
            (
                "initialResult".to_string(),
                verify_to_json(&self.initial_result),
            ),
            (
                "finalResult".to_string(),
                verify_to_json(&self.final_result),
            ),
            ("passed".to_string(), JsonValue::Bool(self.passed)),
            ("rounds".to_string(), JsonValue::Number(self.rounds as f64)),
            (
                "ledger".to_string(),
                JsonValue::Array(self.ledger.iter().map(ledger_to_json).collect()),
            ),
            (
                "ledgerLines".to_string(),
                JsonValue::Array(
                    self.ledger_lines
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "humanReport".to_string(),
                JsonValue::Array(
                    self.human_report
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "requiresHumanReview".to_string(),
                JsonValue::Bool(self.requires_human_review),
            ),
        ])
    }
}

/// Returns the default rubric matching `DEFAULT_INFERENCE_RUBRIC`.
pub fn default_inference_rubric() -> InferenceRubric {
    InferenceRubric {
        version: 1,
        pass_threshold: 80,
        max_rounds: 3,
        checks: vec![
            RubricCheckSpec {
                id: "valid_envelope".to_string(),
                weight: 20,
                threshold: 20,
                description: "Record kind is classify|detect|generate, model is non-empty, and provider is normalized (webgpu|wasm|cpu).".to_string(),
            },
            RubricCheckSpec {
                id: "normalized_scores".to_string(),
                weight: 25,
                threshold: 25,
                description: "Classification/detection scores are finite in [0,1], descending (and classify sums near 1); generate tokenIds are non-negative integers.".to_string(),
            },
            RubricCheckSpec {
                id: "clean_labels_and_text".to_string(),
                weight: 20,
                threshold: 20,
                description: "Labels and generated text are non-empty strings free of leading/trailing whitespace or control characters.".to_string(),
            },
            RubricCheckSpec {
                id: "valid_bbox_geometry".to_string(),
                weight: 20,
                threshold: 20,
                description: "Detection bboxes [x1,y1,x2,y2] are finite, non-degenerate (x1 < x2, y1 < y2), and within image bounds.".to_string(),
            },
            RubricCheckSpec {
                id: "finite_latency_metadata".to_string(),
                weight: 15,
                threshold: 15,
                description: "Inference latencyMs is a finite non-negative number.".to_string(),
            },
        ],
    }
}

/// Verifies an inference record and applies bounded mechanical repairs up to `max_rounds` (clamped to `1..=3`).
pub fn repair_inference_output(
    record: &JsonValue,
    rubric: Option<&InferenceRubric>,
    max_rounds: Option<i64>,
) -> Result<RepairResult, RepairError> {
    if !matches!(record, JsonValue::Object(_)) {
        return Err(RepairError::InvalidInput(
            "record must be a JSON object".to_string(),
        ));
    }
    let default_rubric = default_inference_rubric();
    let active_rubric = rubric.unwrap_or(&default_rubric);
    let requested = max_rounds.unwrap_or(active_rubric.max_rounds);
    let cap = requested.clamp(1, 3);

    let mut working = record.clone();
    let initial_result = verify_inference_output(&working, active_rubric)?;
    let mut current = initial_result.clone();
    let mut ledger = Vec::new();
    let mut ledger_lines = Vec::new();

    let mut round: i64 = 1;
    while round <= cap {
        if current.passed || !current.issues.iter().any(|i| i.mechanical) {
            break;
        }
        let fixes_applied = apply_mechanical_fixes(&mut working, &current.issues);
        let next_result = verify_inference_output(&working, active_rubric)?;
        let human_report: Vec<String> = next_result
            .issues
            .iter()
            .filter(|i| !i.mechanical)
            .map(|i| format!("{}: {}", i.field, i.message))
            .collect();

        let entry = RepairLedgerEntry {
            record_id: next_result.record_id.clone(),
            round,
            score_before: current.score,
            score_after: next_result.score,
            passed: next_result.passed,
            fixes_applied: fixes_applied.clone(),
            human_report,
        };
        ledger_lines.push(ledger_to_json(&entry).to_json_string());
        ledger.push(entry);
        current = next_result;
        if fixes_applied.is_empty() {
            break;
        }
        round = round
            .checked_add(1)
            .ok_or(RepairError::ArithmeticOverflow)?;
    }

    let final_human_report: Vec<String> = current
        .issues
        .iter()
        .filter(|i| !i.mechanical)
        .map(|i| format!("{}: {}", i.field, i.message))
        .collect();
    let requires_human_review = !final_human_report.is_empty() || !current.passed;
    let rounds = ledger.len() as i64;

    Ok(RepairResult {
        record: working,
        initial_result,
        final_result: current.clone(),
        passed: current.passed,
        rounds,
        ledger,
        ledger_lines,
        human_report: final_human_report,
        requires_human_review,
    })
}

fn clean_text(raw: &str) -> String {
    raw.chars()
        .filter(|&c| {
            let code = c as u32;
            code > 0x1F && code != 0x7F
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn is_dirty_text(raw: &str) -> bool {
    raw != clean_text(raw)
}

fn parse_finite_num(val: &JsonValue) -> Option<f64> {
    match val {
        JsonValue::Number(n) if n.is_finite() => Some(*n),
        JsonValue::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            let parsed = trimmed.parse::<f64>().ok()?;
            if parsed.is_finite() {
                Some(parsed)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn js_to_string(val: &JsonValue) -> String {
    match val {
        JsonValue::Null => "null".to_string(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => format_js_num(*n),
        JsonValue::String(s) => s.clone(),
        JsonValue::Array(_) => "[array]".to_string(),
        JsonValue::Object(_) => "[object Object]".to_string(),
    }
}

fn format_js_num(n: f64) -> String {
    if n == 0.0 {
        return "0".to_string();
    }
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

fn get_bounds(record: &JsonValue) -> (f64, f64) {
    let w = record
        .get("imageWidth")
        .and_then(JsonValue::as_f64)
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0);
    let h = record
        .get("imageHeight")
        .and_then(JsonValue::as_f64)
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0);
    (w, h)
}

fn is_valid_kind(kind: &str) -> bool {
    matches!(kind, "classify" | "detect" | "generate")
}

fn is_valid_provider(prov: &str) -> bool {
    matches!(prov, "webgpu" | "wasm" | "cpu")
}

fn push_issue(
    issues: &mut Vec<VerificationIssue>,
    check_id: &str,
    code: &str,
    field: &str,
    message: String,
    mechanical: bool,
) {
    issues.push(VerificationIssue {
        check_id: check_id.to_string(),
        code: code.to_string(),
        field: field.to_string(),
        message,
        mechanical,
    });
}

fn evaluate_envelope(record: &JsonValue, issues: &mut Vec<VerificationIssue>) -> bool {
    let mut ok = true;
    match record.get("kind").and_then(JsonValue::as_str) {
        Some(k) if is_valid_kind(k) => {}
        other => {
            ok = false;
            let k_str = match other {
                Some(s) => s.to_string(),
                None => record
                    .get("kind")
                    .map(js_to_string)
                    .unwrap_or_else(|| "undefined".to_string()),
            };
            push_issue(
                issues,
                "valid_envelope",
                "UNKNOWN_KIND",
                "kind",
                format!("Unsupported inference kind: {k_str}"),
                false,
            );
        }
    }

    match record.get("model").and_then(JsonValue::as_str) {
        Some(m) if !clean_text(m).is_empty() => {
            if is_dirty_text(m) {
                ok = false;
                push_issue(
                    issues,
                    "valid_envelope",
                    "MODEL_WHITESPACE",
                    "model",
                    "Model identifier contains surrounding whitespace or control characters."
                        .to_string(),
                    true,
                );
            }
        }
        _ => {
            ok = false;
            push_issue(
                issues,
                "valid_envelope",
                "EMPTY_MODEL",
                "model",
                "Model identifier is empty and cannot be guessed.".to_string(),
                false,
            );
        }
    }

    match record.get("provider") {
        None | Some(JsonValue::Null) => {
            ok = false;
            push_issue(
                issues,
                "valid_envelope",
                "MISSING_PROVIDER",
                "provider",
                "Provider omitted; default to wasm.".to_string(),
                true,
            );
        }
        Some(v) => {
            let raw_prov = js_to_string(v);
            if raw_prov.trim().is_empty() {
                ok = false;
                push_issue(
                    issues,
                    "valid_envelope",
                    "MISSING_PROVIDER",
                    "provider",
                    "Provider omitted; default to wasm.".to_string(),
                    true,
                );
            } else {
                let norm_prov = clean_text(&raw_prov).to_lowercase();
                if !is_valid_provider(&norm_prov) {
                    ok = false;
                    push_issue(
                        issues,
                        "valid_envelope",
                        "UNKNOWN_PROVIDER",
                        "provider",
                        format!("Unknown provider \"{raw_prov}\"."),
                        false,
                    );
                } else if raw_prov != norm_prov {
                    ok = false;
                    push_issue(
                        issues,
                        "valid_envelope",
                        "PROVIDER_CASE_OR_WS",
                        "provider",
                        format!("Provider \"{raw_prov}\" needs normalization to \"{norm_prov}\"."),
                        true,
                    );
                }
            }
        }
    }
    ok
}

fn evaluate_scores(record: &JsonValue, issues: &mut Vec<VerificationIssue>) -> bool {
    let kind = record.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let output = record.get("output").unwrap_or(&JsonValue::Null);

    if kind == "generate" {
        if !matches!(output, JsonValue::Object(_)) {
            push_issue(
                issues,
                "normalized_scores",
                "INVALID_GENERATE_OUTPUT",
                "output",
                "Generation output must be an object with text and tokenIds.".to_string(),
                false,
            );
            return false;
        }
        let Some(token_ids) = output.get("tokenIds").and_then(JsonValue::as_array) else {
            push_issue(
                issues,
                "normalized_scores",
                "MISSING_TOKEN_IDS",
                "output.tokenIds",
                "tokenIds array is missing or empty and cannot be invented.".to_string(),
                false,
            );
            return false;
        };
        if token_ids.is_empty() {
            push_issue(
                issues,
                "normalized_scores",
                "MISSING_TOKEN_IDS",
                "output.tokenIds",
                "tokenIds array is missing or empty and cannot be invented.".to_string(),
                false,
            );
            return false;
        }
        let mut ok = true;
        for (idx, tok) in token_ids.iter().enumerate() {
            match parse_finite_num(tok) {
                Some(n) if n.fract() == 0.0 && n >= 0.0 => {
                    if matches!(tok, JsonValue::String(_)) {
                        ok = false;
                        push_issue(
                            issues,
                            "normalized_scores",
                            "STRING_TOKEN_ID",
                            &format!("output.tokenIds[{idx}]"),
                            format!(
                                "Token ID \"{}\" is a string and should be coerced to integer.",
                                js_to_string(tok)
                            ),
                            true,
                        );
                    }
                }
                _ => {
                    ok = false;
                    push_issue(
                        issues,
                        "normalized_scores",
                        "INVALID_TOKEN_ID",
                        &format!("output.tokenIds[{idx}]"),
                        format!(
                            "Token ID \"{}\" is not a non-negative integer.",
                            js_to_string(tok)
                        ),
                        false,
                    );
                }
            }
        }
        return ok;
    }

    let Some(items) = output.as_array() else {
        push_issue(
            issues,
            "normalized_scores",
            "EMPTY_OR_INVALID_OUTPUT",
            "output",
            "Output array is empty or malformed.".to_string(),
            false,
        );
        return false;
    };
    if kind == "classify" && items.is_empty() {
        push_issue(
            issues,
            "normalized_scores",
            "EMPTY_OR_INVALID_OUTPUT",
            "output",
            "Output array is empty or malformed.".to_string(),
            false,
        );
        return false;
    }

    let mut ok = true;
    let mut numeric_scores = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let raw = item.get("score").unwrap_or(&JsonValue::Null);
        let Some(num) = parse_finite_num(raw).filter(|&n| (-0.05..=1.05).contains(&n)) else {
            ok = false;
            push_issue(
                issues,
                "normalized_scores",
                "CORRUPT_SCORE",
                &format!("output[{idx}].score"),
                format!(
                    "Score \"{}\" is corrupted outside [-0.05, 1.05].",
                    js_to_string(raw)
                ),
                false,
            );
            continue;
        };
        numeric_scores.push(num);
        if matches!(raw, JsonValue::String(_)) {
            ok = false;
            push_issue(
                issues,
                "normalized_scores",
                "STRING_SCORE",
                &format!("output[{idx}].score"),
                format!(
                    "Score \"{}\" should be coerced to number.",
                    js_to_string(raw)
                ),
                true,
            );
        }
        if !(0.0..=1.0).contains(&num) {
            ok = false;
            push_issue(
                issues,
                "normalized_scores",
                "SCORE_CLAMP_DRIFT",
                &format!("output[{idx}].score"),
                format!(
                    "Score {} has minor drift outside [0,1] and can be clamped.",
                    format_js_num(num)
                ),
                true,
            );
        }
    }

    if numeric_scores.len() == items.len() {
        for pair in numeric_scores.windows(2) {
            if pair[0] < pair[1] {
                ok = false;
                push_issue(
                    issues,
                    "normalized_scores",
                    "UNSORTED_SCORES",
                    "output",
                    "Output scores are not sorted descending.".to_string(),
                    true,
                );
                break;
            }
        }
        if kind == "classify" && !numeric_scores.is_empty() {
            let clamped_sum: f64 = numeric_scores.iter().map(|s| s.clamp(0.0, 1.0)).sum();
            if clamped_sum <= 0.0 {
                ok = false;
                push_issue(
                    issues,
                    "normalized_scores",
                    "ZERO_SCORE_SUM",
                    "output",
                    "Classification scores sum to zero and cannot be normalized.".to_string(),
                    false,
                );
            } else {
                let raw_sum: f64 = numeric_scores.iter().sum();
                if !(0.99..=1.01).contains(&raw_sum) {
                    ok = false;
                    push_issue(
                        issues,
                        "normalized_scores",
                        "UNNORMALIZED_SUM",
                        "output",
                        format!("Classification scores sum to {raw_sum:.4} instead of 1."),
                        true,
                    );
                }
            }
        }
    }
    ok
}

fn evaluate_labels_and_text(record: &JsonValue, issues: &mut Vec<VerificationIssue>) -> bool {
    let kind = record.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let output = record.get("output").unwrap_or(&JsonValue::Null);

    if kind == "generate" {
        let Some(text) = output.get("text").and_then(JsonValue::as_str) else {
            push_issue(
                issues,
                "clean_labels_and_text",
                "MISSING_TEXT",
                "output.text",
                "Generated text is missing.".to_string(),
                false,
            );
            return false;
        };
        let cleaned = clean_text(text);
        if cleaned.is_empty() {
            push_issue(
                issues,
                "clean_labels_and_text",
                "EMPTY_TEXT",
                "output.text",
                "Generated text is empty and cannot be guessed.".to_string(),
                false,
            );
            return false;
        }
        if text != cleaned {
            push_issue(
                issues,
                "clean_labels_and_text",
                "DIRTY_TEXT",
                "output.text",
                "Generated text contains control characters or surrounding whitespace.".to_string(),
                true,
            );
            return false;
        }
        return true;
    }

    let Some(items) = output.as_array() else {
        return false;
    };
    let mut ok = true;
    for (idx, item) in items.iter().enumerate() {
        match item.get("label").and_then(JsonValue::as_str) {
            Some(label) if !clean_text(label).is_empty() => {
                if is_dirty_text(label) {
                    ok = false;
                    let mut quoted = String::new();
                    write_json_str(label, &mut quoted);
                    push_issue(
                        issues,
                        "clean_labels_and_text",
                        "DIRTY_LABEL",
                        &format!("output[{idx}].label"),
                        format!(
                            "Label \"{quoted}\" has surrounding whitespace or control characters."
                        ),
                        true,
                    );
                }
            }
            _ => {
                ok = false;
                push_issue(
                    issues,
                    "clean_labels_and_text",
                    "EMPTY_LABEL",
                    &format!("output[{idx}].label"),
                    "Item label is missing or empty and cannot be guessed.".to_string(),
                    false,
                );
            }
        }
    }
    ok
}

fn evaluate_bboxes(record: &JsonValue, issues: &mut Vec<VerificationIssue>) -> bool {
    let kind = record.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    if kind != "detect" {
        return true;
    }
    let Some(items) = record.get("output").and_then(JsonValue::as_array) else {
        return false;
    };
    let (w, h) = get_bounds(record);
    let mut ok = true;

    for (idx, item) in items.iter().enumerate() {
        let Some(bbox) = item.get("bbox").and_then(JsonValue::as_array) else {
            ok = false;
            push_issue(
                issues,
                "valid_bbox_geometry",
                "MALFORMED_BBOX",
                &format!("output[{idx}].bbox"),
                "BBox must contain 4 finite coordinates.".to_string(),
                false,
            );
            continue;
        };
        if bbox.len() != 4 {
            ok = false;
            push_issue(
                issues,
                "valid_bbox_geometry",
                "MALFORMED_BBOX",
                &format!("output[{idx}].bbox"),
                "BBox must contain 4 finite coordinates.".to_string(),
                false,
            );
            continue;
        }
        let coords: Option<Vec<f64>> = bbox.iter().map(parse_finite_num).collect();
        let Some(coords) = coords else {
            ok = false;
            push_issue(
                issues,
                "valid_bbox_geometry",
                "MALFORMED_BBOX",
                &format!("output[{idx}].bbox"),
                "BBox must contain 4 finite coordinates.".to_string(),
                false,
            );
            continue;
        };
        let (x1, y1, x2, y2) = (coords[0], coords[1], coords[2], coords[3]);
        let nx1 = x1.min(x2).clamp(0.0, w);
        let nx2 = x1.max(x2).clamp(0.0, w);
        let ny1 = y1.min(y2).clamp(0.0, h);
        let ny2 = y1.max(y2).clamp(0.0, h);

        if nx1 >= nx2 || ny1 >= ny2 {
            ok = false;
            push_issue(
                issues,
                "valid_bbox_geometry",
                "DEGENERATE_BBOX",
                &format!("output[{idx}].bbox"),
                format!(
                    "BBox [{},{},{},{}] has zero or negative area.",
                    format_js_num(x1),
                    format_js_num(y1),
                    format_js_num(x2),
                    format_js_num(y2)
                ),
                false,
            );
            continue;
        }
        let any_str = bbox.iter().any(|v| matches!(v, JsonValue::String(_)));
        if x1 > x2 || y1 > y2 || x1 < 0.0 || y1 < 0.0 || x2 > w || y2 > h || any_str {
            ok = false;
            push_issue(
                issues,
                "valid_bbox_geometry",
                "BBOX_ORDER_OR_BOUNDS",
                &format!("output[{idx}].bbox"),
                format!(
                    "BBox [{},{},{},{}] requires coordinate ordering or clamping to [{}, {}].",
                    format_js_num(x1),
                    format_js_num(y1),
                    format_js_num(x2),
                    format_js_num(y2),
                    format_js_num(w),
                    format_js_num(h)
                ),
                true,
            );
        }
    }
    ok
}

fn evaluate_latency(record: &JsonValue, issues: &mut Vec<VerificationIssue>) -> bool {
    match record.get("latencyMs") {
        None | Some(JsonValue::Null) => {
            push_issue(
                issues,
                "finite_latency_metadata",
                "MISSING_LATENCY",
                "latencyMs",
                "latencyMs omitted; default to 0.".to_string(),
                true,
            );
            false
        }
        Some(JsonValue::String(s)) if s.is_empty() => {
            push_issue(
                issues,
                "finite_latency_metadata",
                "MISSING_LATENCY",
                "latencyMs",
                "latencyMs omitted; default to 0.".to_string(),
                true,
            );
            false
        }
        Some(v) => match parse_finite_num(v) {
            Some(n) if n >= 0.0 => {
                if matches!(v, JsonValue::String(_)) {
                    push_issue(
                        issues,
                        "finite_latency_metadata",
                        "STRING_LATENCY",
                        "latencyMs",
                        format!(
                            "latencyMs \"{}\" should be coerced to number.",
                            js_to_string(v)
                        ),
                        true,
                    );
                    false
                } else {
                    true
                }
            }
            _ => {
                push_issue(
                    issues,
                    "finite_latency_metadata",
                    "INVALID_LATENCY",
                    "latencyMs",
                    format!("latencyMs \"{}\" is invalid or negative.", js_to_string(v)),
                    false,
                );
                false
            }
        },
    }
}

fn verify_inference_output(
    record: &JsonValue,
    rubric: &InferenceRubric,
) -> Result<VerifyResult, RepairError> {
    let mut issues = Vec::new();
    let pass_envelope = evaluate_envelope(record, &mut issues);
    let pass_scores = evaluate_scores(record, &mut issues);
    let pass_labels = evaluate_labels_and_text(record, &mut issues);
    let pass_bboxes = evaluate_bboxes(record, &mut issues);
    let pass_latency = evaluate_latency(record, &mut issues);

    let mut check_results = Vec::with_capacity(rubric.checks.len());
    let mut score: i64 = 0;
    for chk in &rubric.checks {
        let passed = match chk.id.as_str() {
            "valid_envelope" => pass_envelope,
            "normalized_scores" => pass_scores,
            "clean_labels_and_text" => pass_labels,
            "valid_bbox_geometry" => pass_bboxes,
            "finite_latency_metadata" => pass_latency,
            _ => false,
        };
        let earned = if passed { chk.weight } else { 0 };
        score = score
            .checked_add(earned)
            .ok_or(RepairError::ArithmeticOverflow)?;
        check_results.push(CheckScore {
            id: chk.id.clone(),
            weight: chk.weight,
            threshold: chk.threshold,
            earned,
            passed,
        });
    }

    let passed =
        score >= rubric.pass_threshold && check_results.iter().all(|c| c.earned >= c.threshold);
    let record_id = record
        .get("id")
        .and_then(JsonValue::as_str)
        .unwrap_or("unnamed")
        .to_string();

    Ok(VerifyResult {
        record_id,
        score,
        pass_threshold: rubric.pass_threshold,
        passed,
        check_results,
        issues,
    })
}

fn has_mech(issues: &[VerificationIssue], code: &str) -> bool {
    issues.iter().any(|i| i.mechanical && i.code == code)
}

fn apply_mechanical_fixes(record: &mut JsonValue, issues: &[VerificationIssue]) -> Vec<String> {
    let mut fixed = Vec::new();

    if has_mech(issues, "MODEL_WHITESPACE") {
        if let Some(m) = record.get("model").and_then(JsonValue::as_str) {
            let cleaned = clean_text(m);
            record.set("model", JsonValue::String(cleaned));
            fixed.push("trimmed model whitespace/control chars".to_string());
        }
    }

    if has_mech(issues, "MISSING_PROVIDER") {
        record.set("provider", JsonValue::String("wasm".to_string()));
        fixed.push("defaulted missing provider to wasm".to_string());
    } else if has_mech(issues, "PROVIDER_CASE_OR_WS") {
        if let Some(p) = record.get("provider").cloned() {
            let norm = clean_text(&js_to_string(&p)).to_lowercase();
            record.set("provider", JsonValue::String(norm.clone()));
            fixed.push(format!("normalized provider to {norm}"));
        }
    }

    if has_mech(issues, "MISSING_LATENCY") {
        record.set("latencyMs", JsonValue::Number(0.0));
        fixed.push("defaulted missing latencyMs to 0".to_string());
    } else if has_mech(issues, "STRING_LATENCY") {
        if let Some(parsed) = record
            .get("latencyMs")
            .and_then(parse_finite_num)
            .filter(|&n| n >= 0.0)
        {
            record.set("latencyMs", JsonValue::Number(parsed));
            fixed.push("coerced latencyMs string to number".to_string());
        }
    }

    let kind = record
        .get("kind")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let (w, h) = get_bounds(record);

    if kind == "generate" {
        if let Some(out) = record.get("output").cloned() {
            if matches!(out, JsonValue::Object(_)) {
                let mut next_out = out;
                if has_mech(issues, "DIRTY_TEXT") {
                    if let Some(text) = next_out.get("text").and_then(JsonValue::as_str) {
                        let cleaned = clean_text(text);
                        next_out.set("text", JsonValue::String(cleaned));
                        fixed.push(
                            "trimmed control characters/whitespace from output.text".to_string(),
                        );
                    }
                }
                if has_mech(issues, "STRING_TOKEN_ID") {
                    if let Some(tokens) = next_out.get("tokenIds").and_then(JsonValue::as_array) {
                        let mapped: Vec<JsonValue> = tokens
                            .iter()
                            .map(|tok| {
                                if matches!(tok, JsonValue::String(_)) {
                                    if let Some(n) = parse_finite_num(tok)
                                        .filter(|&v| v.fract() == 0.0 && v >= 0.0)
                                    {
                                        return JsonValue::Number(n);
                                    }
                                }
                                tok.clone()
                            })
                            .collect();
                        next_out.set("tokenIds", JsonValue::Array(mapped));
                        fixed.push("coerced string tokenIds to integers".to_string());
                    }
                }
                record.set("output", next_out);
            }
        }
    }

    if kind == "classify" || kind == "detect" {
        if let Some(JsonValue::Array(mut items)) = record.get("output").cloned() {
            if has_mech(issues, "DIRTY_LABEL") {
                for item in &mut items {
                    if let Some(label) = item.get("label").and_then(JsonValue::as_str) {
                        let cleaned = clean_text(label);
                        item.set("label", JsonValue::String(cleaned));
                    }
                }
                fixed.push("trimmed control characters/whitespace from labels".to_string());
            }

            if has_mech(issues, "STRING_SCORE") || has_mech(issues, "SCORE_CLAMP_DRIFT") {
                for item in &mut items {
                    if let Some(n) = item
                        .get("score")
                        .and_then(parse_finite_num)
                        .filter(|&v| (-0.05..=1.05).contains(&v))
                    {
                        item.set("score", JsonValue::Number(n.clamp(0.0, 1.0)));
                    }
                }
                fixed.push("coerced and clamped numeric scores into [0,1]".to_string());
            }

            if kind == "classify" && has_mech(issues, "UNNORMALIZED_SUM") {
                let nums: Option<Vec<f64>> = items
                    .iter()
                    .map(|item| {
                        item.get("score")
                            .and_then(parse_finite_num)
                            .filter(|&v| (0.0..=1.0).contains(&v))
                    })
                    .collect();
                if let Some(nums) = nums {
                    let total: f64 = nums.iter().sum();
                    if total > 0.0 {
                        for (item, n) in items.iter_mut().zip(nums.iter()) {
                            let rounded = format!("{:.6}", n / total)
                                .parse::<f64>()
                                .unwrap_or(n / total);
                            item.set("score", JsonValue::Number(rounded));
                        }
                        fixed.push(
                            "normalized classification score distribution to sum=1".to_string(),
                        );
                    }
                }
            }

            if has_mech(issues, "UNSORTED_SCORES") {
                let sortable = items
                    .iter()
                    .all(|item| item.get("score").and_then(parse_finite_num).is_some());
                if sortable {
                    items.sort_by(|a, b| {
                        let sa = a.get("score").and_then(parse_finite_num).unwrap_or(0.0);
                        let sb = b.get("score").and_then(parse_finite_num).unwrap_or(0.0);
                        sb.total_cmp(&sa)
                    });
                    fixed.push("sorted outputs by descending score".to_string());
                }
            }

            if kind == "detect" && has_mech(issues, "BBOX_ORDER_OR_BOUNDS") {
                for item in &mut items {
                    let coords_opt = item
                        .get("bbox")
                        .and_then(JsonValue::as_array)
                        .filter(|b| b.len() == 4)
                        .and_then(|b| b.iter().map(parse_finite_num).collect::<Option<Vec<f64>>>());
                    if let Some(coords) = coords_opt {
                        let (x1, y1, x2, y2) = (coords[0], coords[1], coords[2], coords[3]);
                        let nx1 = x1.min(x2).clamp(0.0, w);
                        let nx2 = x1.max(x2).clamp(0.0, w);
                        let ny1 = y1.min(y2).clamp(0.0, h);
                        let ny2 = y1.max(y2).clamp(0.0, h);
                        if nx1 < nx2 && ny1 < ny2 {
                            item.set(
                                "bbox",
                                JsonValue::Array(vec![
                                    JsonValue::Number(nx1),
                                    JsonValue::Number(ny1),
                                    JsonValue::Number(nx2),
                                    JsonValue::Number(ny2),
                                ]),
                            );
                        }
                    }
                }
                fixed.push(format!(
                    "reordered/clamped bbox coordinates into [0..{}, 0..{}]",
                    format_js_num(w),
                    format_js_num(h)
                ));
            }

            record.set("output", JsonValue::Array(items));
        }
    }

    fixed
}

fn verify_to_json(v: &VerifyResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            "recordId".to_string(),
            JsonValue::String(v.record_id.clone()),
        ),
        ("score".to_string(), JsonValue::Number(v.score as f64)),
        (
            "passThreshold".to_string(),
            JsonValue::Number(v.pass_threshold as f64),
        ),
        ("passed".to_string(), JsonValue::Bool(v.passed)),
        (
            "checkResults".to_string(),
            JsonValue::Array(
                v.check_results
                    .iter()
                    .map(|c| {
                        JsonValue::Object(vec![
                            ("id".to_string(), JsonValue::String(c.id.clone())),
                            ("weight".to_string(), JsonValue::Number(c.weight as f64)),
                            (
                                "threshold".to_string(),
                                JsonValue::Number(c.threshold as f64),
                            ),
                            ("earned".to_string(), JsonValue::Number(c.earned as f64)),
                            ("passed".to_string(), JsonValue::Bool(c.passed)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "issues".to_string(),
            JsonValue::Array(
                v.issues
                    .iter()
                    .map(|i| {
                        JsonValue::Object(vec![
                            ("checkId".to_string(), JsonValue::String(i.check_id.clone())),
                            ("code".to_string(), JsonValue::String(i.code.clone())),
                            ("field".to_string(), JsonValue::String(i.field.clone())),
                            ("message".to_string(), JsonValue::String(i.message.clone())),
                            ("mechanical".to_string(), JsonValue::Bool(i.mechanical)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn ledger_to_json(e: &RepairLedgerEntry) -> JsonValue {
    JsonValue::Object(vec![
        (
            "recordId".to_string(),
            JsonValue::String(e.record_id.clone()),
        ),
        ("round".to_string(), JsonValue::Number(e.round as f64)),
        (
            "scoreBefore".to_string(),
            JsonValue::Number(e.score_before as f64),
        ),
        (
            "scoreAfter".to_string(),
            JsonValue::Number(e.score_after as f64),
        ),
        ("passed".to_string(), JsonValue::Bool(e.passed)),
        (
            "fixesApplied".to_string(),
            JsonValue::Array(
                e.fixes_applied
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        ),
        (
            "humanReport".to_string(),
            JsonValue::Array(
                e.human_report
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        ),
    ])
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(value: &JsonValue, out: &mut String) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => out.push_str(&format_js_num(*n)),
        JsonValue::String(s) => write_json_str(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_json_str(k, out);
                out.push(':');
                write_json(v, out);
            }
            out.push('}');
        }
    }
}
