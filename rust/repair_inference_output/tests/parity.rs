//! Parity: the crate must agree with the original `repairInferenceOutput` on every case of `fixtures/repair_inference_output.json`.
use serde_json::Value;

fn from_serde(v: &Value) -> repair_inference_output::JsonValue {
    use repair_inference_output::JsonValue;
    match v {
        Value::Null => JsonValue::Null,
        Value::Bool(b) => JsonValue::Bool(*b),
        Value::Number(n) => JsonValue::Number(n.as_f64().unwrap_or(0.0)),
        Value::String(s) => JsonValue::String(s.clone()),
        Value::Array(items) => JsonValue::Array(items.iter().map(from_serde).collect()),
        Value::Object(map) => JsonValue::Object(
            map.iter()
                .map(|(k, val)| (k.clone(), from_serde(val)))
                .collect(),
        ),
    }
}

fn to_serde(v: &repair_inference_output::JsonValue) -> Value {
    use repair_inference_output::JsonValue;
    match v {
        JsonValue::Null => Value::Null,
        JsonValue::Bool(b) => Value::Bool(*b),
        JsonValue::Number(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                serde_json::json!(*n as i64)
            } else {
                serde_json::json!(n)
            }
        }
        JsonValue::String(s) => Value::String(s.clone()),
        JsonValue::Array(items) => Value::Array(items.iter().map(to_serde).collect()),
        JsonValue::Object(entries) => {
            let mut map = serde_json::Map::new();
            for (k, val) in entries {
                map.insert(k.clone(), to_serde(val));
            }
            Value::Object(map)
        }
    }
}

/// One case. `args` holds the arguments of the original function, in order.
/// An input that the crate refuses must give `Err`.
fn run_case(args: &[Value]) -> Result<Value, String> {
    let record = from_serde(&args[0]);
    let max_rounds = args.get(2).and_then(Value::as_i64);
    let answer = repair_inference_output::repair_inference_output(&record, None, max_rounds)
        .map_err(|e| e.to_string())?;
    Ok(to_serde(&answer.to_json_value()))
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0),
                _ => false,
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

#[test]
fn parity_with_the_original_on_every_case() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/repair_inference_output.json"
    );
    let text = std::fs::read_to_string(path).expect("the fixtures file");
    let data: Value = serde_json::from_str(&text).expect("valid JSON");
    let cases = data["cases"].as_array().expect("a list of cases");
    assert!(cases.len() >= 10, "only {} cases", cases.len());
    for case in cases {
        let args = case["args"].as_array().expect("a list of arguments");
        match (run_case(args), case.get("expected")) {
            (Ok(got), Some(want)) => {
                assert!(same(&got, want), "{}: got {got}, want {want}", case["name"])
            }
            (Err(_), None) => {}
            (got, want) => panic!("{}: got {got:?}, want {want:?}", case["name"]),
        }
    }
}
