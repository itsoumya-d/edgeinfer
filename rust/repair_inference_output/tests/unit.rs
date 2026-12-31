use repair_inference_output::*;

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

#[test]
fn normal_clean_classify_passes_without_repairs() {
    let rec = obj(vec![
        ("id", JsonValue::String("c1".into())),
        ("kind", JsonValue::String("classify".into())),
        ("model", JsonValue::String("mobilenet-v3".into())),
        ("provider", JsonValue::String("webgpu".into())),
        ("latencyMs", JsonValue::Number(12.0)),
        (
            "output",
            JsonValue::Array(vec![
                obj(vec![
                    ("label", JsonValue::String("cat".into())),
                    ("score", JsonValue::Number(0.7)),
                ]),
                obj(vec![
                    ("label", JsonValue::String("dog".into())),
                    ("score", JsonValue::Number(0.3)),
                ]),
            ]),
        ),
    ]);
    let res = repair_inference_output(&rec, None, None).unwrap();
    assert!(res.passed);
    assert_eq!(res.rounds, 0);
    assert_eq!(res.final_result.score, 100);
    assert!(!res.requires_human_review);
}

#[test]
fn invalid_non_object_record_is_refused() {
    let err = repair_inference_output(&JsonValue::Null, None, None).unwrap_err();
    assert!(matches!(err, RepairError::InvalidInput(_)));
}

#[test]
fn empty_model_and_label_require_human_review() {
    let rec = obj(vec![
        ("id", JsonValue::String("e1".into())),
        ("kind", JsonValue::String("classify".into())),
        ("model", JsonValue::String("   ".into())),
        ("provider", JsonValue::String("wasm".into())),
        ("latencyMs", JsonValue::Number(5.0)),
        (
            "output",
            JsonValue::Array(vec![obj(vec![
                ("label", JsonValue::String("  ".into())),
                ("score", JsonValue::Number(1.0)),
            ])]),
        ),
    ]);
    let res = repair_inference_output(&rec, None, None).unwrap();
    assert!(!res.passed);
    assert!(res.requires_human_review);
    assert!(res.human_report.iter().any(|m| m.starts_with("model:")));
    assert!(res
        .human_report
        .iter()
        .any(|m| m.starts_with("output[0].label:")));
}

#[test]
fn order_and_bounds_fix_swapped_detection_bbox() {
    let rec = obj(vec![
        ("id", JsonValue::String("d2".into())),
        ("kind", JsonValue::String("detect".into())),
        ("model", JsonValue::String("ssd".into())),
        ("provider", JsonValue::String("WASM".into())),
        ("latencyMs", JsonValue::String("18".into())),
        ("imageWidth", JsonValue::Number(100.0)),
        ("imageHeight", JsonValue::Number(80.0)),
        (
            "output",
            JsonValue::Array(vec![obj(vec![
                ("label", JsonValue::String("car".into())),
                ("score", JsonValue::String("0.85".into())),
                (
                    "bbox",
                    JsonValue::Array(vec![
                        JsonValue::String("120".into()),
                        JsonValue::String("90".into()),
                        JsonValue::String("-5".into()),
                        JsonValue::String("10".into()),
                    ]),
                ),
            ])]),
        ),
    ]);
    let res = repair_inference_output(&rec, None, None).unwrap();
    assert!(res.passed);
    assert_eq!(res.final_result.score, 100);
    let bbox = res.record.get("output").unwrap().as_array().unwrap()[0]
        .get("bbox")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(bbox[0], JsonValue::Number(0.0));
    assert_eq!(bbox[1], JsonValue::Number(10.0));
    assert_eq!(bbox[2], JsonValue::Number(100.0));
    assert_eq!(bbox[3], JsonValue::Number(80.0));
}

#[test]
fn unicode_and_control_chars_are_cleaned_in_generate_output() {
    let rec = obj(vec![
        ("id", JsonValue::String("u1".into())),
        ("kind", JsonValue::String("generate".into())),
        ("model", JsonValue::String(" café\u{0008} ".into())),
        ("provider", JsonValue::String("wasm".into())),
        ("latencyMs", JsonValue::Number(9.0)),
        (
            "output",
            obj(vec![
                ("text", JsonValue::String("  日本語 🔐\u{0000} ".into())),
                (
                    "tokenIds",
                    JsonValue::Array(vec![
                        JsonValue::Number(10.0),
                        JsonValue::String("20".into()),
                    ]),
                ),
            ]),
        ),
    ]);
    let res = repair_inference_output(&rec, None, None).unwrap();
    assert!(res.passed);
    assert_eq!(
        res.record.get("model"),
        Some(&JsonValue::String("café".into()))
    );
    assert_eq!(
        res.record.get("output").unwrap().get("text"),
        Some(&JsonValue::String("日本語 🔐".into()))
    );
}

#[test]
fn zero_score_sum_stays_unpassed_and_flags_human_review() {
    let rec = obj(vec![
        ("id", JsonValue::String("z1".into())),
        ("kind", JsonValue::String("classify".into())),
        ("model", JsonValue::String("vit".into())),
        ("provider", JsonValue::String("wasm".into())),
        ("latencyMs", JsonValue::Number(4.0)),
        (
            "output",
            JsonValue::Array(vec![
                obj(vec![
                    ("label", JsonValue::String("a".into())),
                    ("score", JsonValue::Number(0.0)),
                ]),
                obj(vec![
                    ("label", JsonValue::String("b".into())),
                    ("score", JsonValue::Number(-0.02)),
                ]),
            ]),
        ),
    ]);
    let res = repair_inference_output(&rec, None, None).unwrap();
    assert!(!res.passed);
    assert!(res.requires_human_review);
}
