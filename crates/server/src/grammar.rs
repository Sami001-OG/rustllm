//! JSON grammar-constrained decoding automaton (subset of JSON Schema).
//!
//! Supports the schema subset used by `response_format`:
//! `type: object` (`properties`, `required`, `additionalProperties: bool`),
//! `type: array` (`items`), `type: string` (optional string `enum`),
//! `type: integer|number|boolean|null`, string/numeric/bool/null `const`,
//! string `enum` without `type`, and inference of object/array from
//! `properties`/`items` when `type` is absent. `$ref`, `allOf`, `anyOf`,
//! `oneOf`, `not` are rejected; other keywords (e.g. `format`,
//! `minLength`) are ignored and therefore NOT enforced (documented subset).
//! Duplicate object keys are rejected (a second occurrence of a key already
//! seen in the same object), and a comma after a value is only accepted when
//! another property can still legally follow (`additionalProperties: true` or
//! an unseen declared property remains), so a closed schema never dead-ends
//! into a key-required state.
//!
//! The automaton consumes generated text character by character and can
//! test whether a candidate token's text is a valid continuation prefix
//! of some JSON document satisfying the schema.

use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub enum Schema {
    Any,
    Object {
        props: Vec<(String, Schema)>,
        required: Vec<String>,
        additional: bool,
    },
    Array {
        items: Box<Schema>,
    },
    Str {
        enum_opts: Option<Vec<String>>,
    },
    Int,
    Number,
    Bool,
    Null,
    ConstText(String),
}

pub fn schema_from_value(v: &Value) -> Result<Schema, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| "schema must be a JSON object".to_string())?;
    for bad in ["$ref", "allOf", "anyOf", "oneOf", "not"] {
        if obj.contains_key(bad) {
            return Err(format!("unsupported schema keyword `{bad}`"));
        }
    }
    if let Some(c) = obj.get("const") {
        return Ok(match c {
            Value::String(s) => Schema::Str {
                enum_opts: Some(vec![s.clone()]),
            },
            Value::Bool(_) | Value::Number(_) | Value::Null => Schema::ConstText(
                serde_json::to_string(c).map_err(|e| e.to_string())?,
            ),
            _ => return Err("`const` must be a string, number, boolean, or null".into()),
        });
    }
    if let Some(en) = obj.get("enum") {
        let arr = en
            .as_array()
            .ok_or_else(|| "`enum` must be an array".to_string())?;
        let mut opts = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| "only string `enum` values are supported".to_string())?;
            opts.push(s.to_string());
        }
        return Ok(Schema::Str {
            enum_opts: Some(opts),
        });
    }
    let ty = obj.get("type").and_then(|t| t.as_str());
    match ty {
        Some("object") | None if obj.contains_key("properties") || ty == Some("object") => {
            let mut props = Vec::new();
            if let Some(p) = obj.get("properties") {
                let pobj = p
                    .as_object()
                    .ok_or_else(|| "`properties` must be an object".to_string())?;
                for (k, sub) in pobj {
                    props.push((k.clone(), schema_from_value(sub)?));
                }
            }
            let mut required = Vec::new();
            if let Some(r) = obj.get("required") {
                let rarr = r
                    .as_array()
                    .ok_or_else(|| "`required` must be an array".to_string())?;
                for item in rarr {
                    required.push(
                        item.as_str()
                            .ok_or_else(|| "`required` entries must be strings".to_string())?
                            .to_string(),
                    );
                }
            }
            let additional = match obj.get("additionalProperties") {
                Some(Value::Bool(b)) => *b,
                Some(_) => true, // schema-valued additionalProperties: not enforced (subset)
                None => true,
            };
            Ok(Schema::Object {
                props,
                required,
                additional,
            })
        }
        Some("array") | None if obj.contains_key("items") || ty == Some("array") => {
            let items = match obj.get("items") {
                Some(sub) => Box::new(schema_from_value(sub)?),
                None => Box::new(Schema::Any),
            };
            Ok(Schema::Array { items })
        }
        Some("string") => Ok(Schema::Str { enum_opts: None }),
        Some("integer") => Ok(Schema::Int),
        Some("number") => Ok(Schema::Number),
        Some("boolean") => Ok(Schema::Bool),
        Some("null") => Ok(Schema::Null),
        Some(other) => Err(format!("unsupported schema type `{other}`")),
        None => Ok(Schema::Any),
    }
}

#[derive(Clone, Debug)]
enum ObjPhase {
    StartOrEnd,
    KeyRequired,
    Colon,
    Value,
    After,
}

#[derive(Clone, Debug)]
enum Frame {
    Obj {
        props: Vec<(String, Schema)>,
        required: Vec<String>,
        additional: bool,
        phase: ObjPhase,
        seen: Vec<String>,
        cur_key: String,
    },
    Arr {
        items: Box<Schema>,
        after_comma: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum NumStage {
    Minus,
    Zero,
    Int,
    FracDot,
    Frac,
    ExpMark,
    ExpSign,
    ExpDigits,
}

#[derive(Clone, Debug)]
enum Mode {
    Expect(Schema),
    Frame,
    Str {
        is_key: bool,
        escape: bool,
        uleft: u8,
        uval: u32,
        enum_opts: Option<Vec<String>>,
        cur: String,
    },
    Num {
        stage: NumStage,
        integer_only: bool,
    },
    Lit {
        text: String,
        pos: usize,
    },
    AfterKey,
    AfterValue,
    Done,
}

/// Incremental JSON-prefix automaton for one grammar.
#[derive(Clone, Debug)]
pub struct GrammarState {
    stack: Vec<Frame>,
    mode: Mode,
}

#[derive(Clone, Debug)]
pub struct GrammarSpec {
    pub schema: Schema,
}

impl GrammarSpec {
    pub fn new(schema: Schema) -> Self {
        Self { schema }
    }
    pub fn state(&self) -> GrammarState {
        GrammarState {
            stack: Vec::new(),
            mode: Mode::Expect(self.schema.clone()),
        }
    }
    /// `{"type":"json_object"}` equivalent.
    pub fn json_object() -> Self {
        Self {
            schema: Schema::Object {
                props: Vec::new(),
                required: Vec::new(),
                additional: true,
            },
        }
    }
}

fn is_ws(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}


fn str_prefix_ok(stack: &[Frame], is_key: &bool, enum_opts: &Option<Vec<String>>, cur: &str) -> bool {
    if *is_key {
        if let Some(Frame::Obj {
            props, additional, ..
        }) = stack.last()
        {
            if !*additional {
                return props.iter().any(|(k, _)| k.starts_with(cur));
            }
        }
        return true;
    }
    if let Some(opts) = enum_opts {
        return opts.iter().any(|o| o.starts_with(cur));
    }
    true
}

impl GrammarState {
    pub fn is_complete(&self) -> bool {
        matches!(self.mode, Mode::Done)
    }

    /// True iff appending `text` keeps the output a valid prefix of some
    /// schema-conforming JSON document.
    pub fn can_accept(&self, text: &str) -> bool {
        let mut probe = self.clone();
        probe.feed_str(text)
    }

    /// Feed committed text; returns false (state becomes unusable) on the
    /// first invalid character.
    pub fn feed_str(&mut self, text: &str) -> bool {
        for c in text.chars() {
            if !self.feed_char(c) {
                return false;
            }
        }
        true
    }

    fn complete_value(&mut self) {
        match self.stack.last_mut() {
            None => self.mode = Mode::Done,
            Some(Frame::Obj { phase, .. }) => {
                *phase = ObjPhase::After;
                self.mode = Mode::AfterValue;
            }
            Some(Frame::Arr { .. }) => {
                self.mode = Mode::AfterValue;
            }
        }
    }

    fn close_frame(&mut self) -> bool {
        // validate required keys for objects
        if let Some(Frame::Obj {
            required, seen, ..
        }) = self.stack.last()
        {
            if required.iter().any(|r| !seen.contains(r)) {
                return false;
            }
        }
        self.stack.pop();
        self.complete_value();
        true
    }

    fn begin_value(&mut self, schema: &Schema, c: char) -> bool {
        match schema {
            Schema::Any => {
                let s = match c {
                    '{' => Schema::Object {
                        props: Vec::new(),
                        required: Vec::new(),
                        additional: true,
                    },
                    '[' => Schema::Array {
                        items: Box::new(Schema::Any),
                    },
                    '"' => Schema::Str { enum_opts: None },
                    't' | 'f' => Schema::Bool,
                    'n' => Schema::Null,
                    '-' | '0'..='9' => Schema::Number,
                    _ => return false,
                };
                self.mode = Mode::Expect(s);
                self.feed_char(c)
            }
            Schema::Object {
                props,
                required,
                additional,
            } => {
                if c != '{' {
                    return false;
                }
                self.stack.push(Frame::Obj {
                    props: props.clone(),
                    required: required.clone(),
                    additional: *additional,
                    phase: ObjPhase::StartOrEnd,
                    seen: Vec::new(),
                    cur_key: String::new(),
                });
                self.mode = Mode::Frame;
                true
            }
            Schema::Array { items } => {
                if c != '[' {
                    return false;
                }
                self.stack.push(Frame::Arr {
                    items: items.clone(),
                    after_comma: false,
                });
                self.mode = Mode::Frame;
                true
            }
            Schema::Str { enum_opts } => {
                if c != '"' {
                    return false;
                }
                self.mode = Mode::Str {
                    is_key: false,
                    escape: false,
                    uleft: 0,
                    uval: 0,
                    enum_opts: enum_opts.clone(),
                    cur: String::new(),
                };
                true
            }
            Schema::Int | Schema::Number => {
                let integer_only = matches!(schema, Schema::Int);
                match c {
                    '-' => {
                        self.mode = Mode::Num {
                            stage: NumStage::Minus,
                            integer_only,
                        };
                        true
                    }
                    '0' => {
                        self.mode = Mode::Num {
                            stage: NumStage::Zero,
                            integer_only,
                        };
                        true
                    }
                    '1'..='9' => {
                        self.mode = Mode::Num {
                            stage: NumStage::Int,
                            integer_only,
                        };
                        true
                    }
                    _ => false,
                }
            }
            Schema::Bool => match c {
                't' => {
                    self.mode = Mode::Lit {
                        text: "true".into(),
                        pos: 1,
                    };
                    true
                }
                'f' => {
                    self.mode = Mode::Lit {
                        text: "false".into(),
                        pos: 1,
                    };
                    true
                }
                _ => false,
            },
            Schema::Null => {
                if c != 'n' {
                    return false;
                }
                self.mode = Mode::Lit {
                    text: "null".into(),
                    pos: 1,
                };
                true
            }
            Schema::ConstText(text) => {
                if !text.starts_with(c) {
                    return false;
                }
                if text.chars().count() == 1 {
                    self.complete_value();
                } else {
                    self.mode = Mode::Lit {
                        text: text.clone(),
                        pos: 1,
                    };
                }
                true
            }
        }
    }

    fn feed_frame(&mut self, c: char) -> bool {
        if is_ws(c) {
            self.mode = Mode::Frame;
            return true;
        }
        match self.stack.last_mut() {
            Some(Frame::Obj {
                phase,
                additional,
                props,
                ..
            }) => {
                let want_key = matches!(phase, ObjPhase::StartOrEnd | ObjPhase::KeyRequired);
                if want_key && c == '"' {
                    self.mode = Mode::Str {
                        is_key: true,
                        escape: false,
                        uleft: 0,
                        uval: 0,
                        enum_opts: None,
                        cur: String::new(),
                    };
                    return true;
                }
                if matches!(phase, ObjPhase::StartOrEnd) && c == '}' {
                    let _ = (additional, props);
                    return self.close_frame();
                }
                false
            }
            Some(Frame::Arr { items, after_comma }) => {
                if c == ']' && !*after_comma {
                    return self.close_frame();
                }
                let item_schema = (**items).clone();
                self.mode = Mode::Expect(item_schema);
                self.feed_char(c)
            }
            None => false,
        }
    }

    fn feed_char(&mut self, c: char) -> bool {
        let mode = std::mem::replace(&mut self.mode, Mode::Done);
        match mode {
            Mode::Done => is_ws(c),
            Mode::Frame => self.feed_frame(c),
            Mode::Expect(schema) => {
                if is_ws(c) {
                    self.mode = Mode::Expect(schema);
                    true
                } else {
                    self.begin_value(&schema, c)
                }
            }
            Mode::AfterKey => {
                if is_ws(c) {
                    self.mode = Mode::AfterKey;
                    return true;
                }
                if c != ':' {
                    return false;
                }
                let value_schema = match self.stack.last() {
                    Some(Frame::Obj { props, cur_key, .. }) => props
                        .iter()
                        .find(|(k, _)| k == cur_key)
                        .map(|(_, s)| s.clone())
                        .unwrap_or(Schema::Any),
                    _ => return false,
                };
                if let Some(Frame::Obj { phase, .. }) = self.stack.last_mut() {
                    *phase = ObjPhase::Value;
                }
                self.mode = Mode::Expect(value_schema);
                true
            }
            Mode::AfterValue => {
                if is_ws(c) {
                    self.mode = Mode::AfterValue;
                    return true;
                }
                match self.stack.last_mut() {
                    Some(Frame::Obj {
                        phase,
                        props,
                        additional,
                        seen,
                        ..
                    }) => match c {
                        ',' => {
                            let can_continue = *additional
                                || props.iter().any(|(k, _)| !seen.contains(k));
                            if !can_continue {
                                return false;
                            }
                            *phase = ObjPhase::KeyRequired;
                            self.mode = Mode::Frame;
                            true
                        }
                        '}' => self.close_frame(),
                        _ => false,
                    },
                    Some(Frame::Arr { items, after_comma }) => match c {
                        ',' => {
                            *after_comma = true;
                            let sc = (**items).clone();
                            self.mode = Mode::Expect(sc);
                            true
                        }
                        ']' => self.close_frame(),
                        _ => false,
                    },
                    None => false,
                }
            }
            Mode::Str {
                is_key,
                escape,
                uleft,
                uval,
                enum_opts,
                cur,
            } => self.feed_str_char(c, is_key, escape, uleft, uval, enum_opts, cur),
            Mode::Num {
                stage,
                integer_only,
            } => self.feed_num_char(c, stage, integer_only),
            Mode::Lit { text, pos } => {
                let expected = text.chars().nth(pos);
                if expected != Some(c) {
                    return false;
                }
                let pos = pos + 1;
                if pos >= text.chars().count() {
                    self.complete_value();
                } else {
                    self.mode = Mode::Lit { text, pos };
                }
                true
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_str_char(
        &mut self,
        c: char,
        is_key: bool,
        escape: bool,
        uleft: u8,
        uval: u32,
        enum_opts: Option<Vec<String>>,
        cur: String,
    ) -> bool {
        let stay = |this: &mut Self, escape: bool, uleft: u8, uval: u32, enum_opts: Option<Vec<String>>, cur: String| {
            this.mode = Mode::Str {
                is_key,
                escape,
                uleft,
                uval,
                enum_opts,
                cur,
            };
        };
        let (escape, mut uleft, mut uval, mut cur) = (escape, uleft, uval, cur);
        if uleft > 0 {
            match c.to_digit(16) {
                Some(d) => {
                    uval = (uval << 4) | d;
                    uleft -= 1;
                    if uleft == 0 {
                        cur.push(char::from_u32(uval).unwrap_or('\u{fffd}'));
                        if !str_prefix_ok(&self.stack, &is_key, &enum_opts, &cur) {
                            return false;
                        }
                    }
                    stay(self, escape, uleft, uval, enum_opts, cur);
                    return true;
                }
                None => return false,
            }
        }
        if escape {
            match c {
                '"' => cur.push('"'),
                '\\' => cur.push('\\'),
                '/' => cur.push('/'),
                'b' => cur.push('\u{8}'),
                'f' => cur.push('\u{c}'),
                'n' => cur.push('\n'),
                'r' => cur.push('\r'),
                't' => cur.push('\t'),
                'u' => {
                    stay(self, false, 4, 0, enum_opts, cur);
                    return true;
                }
                _ => return false,
            }
            if !str_prefix_ok(&self.stack, &is_key, &enum_opts, &cur) {
                return false;
            }
            stay(self, false, uleft, uval, enum_opts, cur);
            return true;
        }
        match c {
            '\\' => {
                stay(self, true, uleft, uval, enum_opts, cur);
                true
            }
            '"' => {
                if is_key {
                    self.finish_key(cur)
                } else {
                    if let Some(opts) = &enum_opts {
                        if !opts.iter().any(|o| o == &cur) {
                            return false;
                        }
                    }
                    self.complete_value();
                    true
                }
            }
            c if c < '\u{20}' => false,
            c => {
                cur.push(c);
                if !str_prefix_ok(&self.stack, &is_key, &enum_opts, &cur) {
                    return false;
                }
                stay(self, false, uleft, uval, enum_opts, cur);
                true
            }
        }
    }

    fn feed_num_char(&mut self, c: char, mut stage: NumStage, integer_only: bool) -> bool {
        match stage {
            NumStage::Minus => match c {
                '0' => stage = NumStage::Zero,
                '1'..='9' => stage = NumStage::Int,
                _ => return false,
            },
            NumStage::Zero | NumStage::Int => match c {
                '0'..='9' => {
                    if matches!(stage, NumStage::Zero) {
                        return false;
                    }
                    stage = NumStage::Int;
                }
                '.' if !integer_only => stage = NumStage::FracDot,
                'e' | 'E' if !integer_only => stage = NumStage::ExpMark,
                _ => {
                    self.complete_value();
                    return self.feed_char(c);
                }
            },
            NumStage::FracDot => match c {
                '0'..='9' => stage = NumStage::Frac,
                _ => return false,
            },
            NumStage::Frac => match c {
                '0'..='9' => {}
                'e' | 'E' if !integer_only => stage = NumStage::ExpMark,
                _ => {
                    self.complete_value();
                    return self.feed_char(c);
                }
            },
            NumStage::ExpMark => match c {
                '+' | '-' => stage = NumStage::ExpSign,
                '0'..='9' => stage = NumStage::ExpDigits,
                _ => return false,
            },
            NumStage::ExpSign => match c {
                '0'..='9' => stage = NumStage::ExpDigits,
                _ => return false,
            },
            NumStage::ExpDigits => match c {
                '0'..='9' => {}
                _ => {
                    self.complete_value();
                    return self.feed_char(c);
                }
            },
        }
        self.mode = Mode::Num {
            stage,
            integer_only,
        };
        true
    }

    fn finish_key(&mut self, key: String) -> bool {
        match self.stack.last_mut() {
            Some(Frame::Obj {
                props,
                additional,
                phase,
                seen,
                cur_key,
                ..
            }) => {
                if !*additional && !props.iter().any(|(k, _)| *k == key) {
                    return false;
                }
                if seen.contains(&key) {
                    return false;
                }
                seen.push(key.clone());
                *cur_key = key;
                *phase = ObjPhase::Colon;
                self.mode = Mode::AfterKey;
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn accepts(spec: &GrammarSpec, text: &str) -> bool {
        let mut st = spec.state();
        st.feed_str(text) && st.is_complete()
    }
    fn prefix_ok(spec: &GrammarSpec, text: &str) -> bool {
        spec.state().can_accept(text)
    }

    #[test]
    fn json_object_prefixes() {
        let spec = GrammarSpec::json_object();
        assert!(accepts(&spec, "{\"a\": 1}"));
        assert!(accepts(&spec, "{}"));
        assert!(accepts(&spec, "{\"a\": [true, null, \"x\"]}"));
        assert!(!accepts(&spec, "[1]"));
        assert!(!accepts(&spec, "{\"a\":}"));
        assert!(prefix_ok(&spec, "{\"a\": tru"));
        assert!(!prefix_ok(&spec, "{\"a\": truX"));
        assert!(!prefix_ok(&spec, "{\"a\": 01}"));
        assert!(prefix_ok(&spec, "{\"a\": 1e"));
        assert!(!prefix_ok(&spec, "{\"a\": 1e}"));
    }

    #[test]
    fn schema_required_enum_and_additional() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kind": {"type": "string", "enum": ["cat", "dog"]},
                "count": {"type": "integer"}
            },
            "required": ["name", "kind"],
            "additionalProperties": false
        });
        let spec = GrammarSpec::new(schema_from_value(&schema).unwrap());
        assert!(accepts(&spec, "{\"name\": \"rex\", \"kind\": \"cat\", \"count\": 3}"));
        assert!(!accepts(&spec, "{\"name\": \"rex\"}")); // missing required kind at close
        assert!(prefix_ok(&spec, "{\"name\": \"rex\"")); // not yet closed
        assert!(prefix_ok(&spec, "{\"kind\": \"ca"));
        assert!(!prefix_ok(&spec, "{\"kind\": \"cow\"}"));
        assert!(!prefix_ok(&spec, "{\"other\": 1}")); // additionalProperties false
        assert!(!prefix_ok(&spec, "{\"count\": 1.5}")); // integer only
        assert!(prefix_ok(&spec, "{\"count\": -12"));
    }

    #[test]
    fn nested_arrays_and_const() {
        let schema = json!({"type": "array", "items": {"type": "integer"}});
        let spec = GrammarSpec::new(schema_from_value(&schema).unwrap());
        assert!(accepts(&spec, "[1, 2, -3]"));
        assert!(!accepts(&spec, "[1,]"));
        assert!(prefix_ok(&spec, "[1,"));
        let c = GrammarSpec::new(schema_from_value(&json!({"const": 42})).unwrap());
        assert!(accepts(&c, "42"));
        assert!(!prefix_ok(&c, "43"));
        let b = GrammarSpec::new(schema_from_value(&json!({"type": "boolean"})).unwrap());
        assert!(accepts(&b, "false"));
    }

    #[test]
    fn schema_rejects_unsupported() {
        assert!(schema_from_value(&json!({"$ref": "#/x"})).is_err());
        assert!(schema_from_value(&json!({"oneOf": []})).is_err());
        assert!(schema_from_value(&json!({"type": "widget"})).is_err());
        assert!(schema_from_value(&json!({"enum": [1, 2]})).is_err());
    }

    #[test]
    fn string_escapes_and_keys() {
        let spec = GrammarSpec::json_object();
        assert!(accepts(&spec, "{\"a\\nb\": \"x\\u0041\"}"));
        assert!(!prefix_ok(&spec, "{\"a\\x\": 1}"));
        assert!(!prefix_ok(&spec, "{\"a\": \"bad\nraw\"}"));
    }

    #[test]
    fn duplicate_keys_rejected_and_no_dead_end_comma() {
        let schema = json!({
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["cat"]}},
            "required": ["kind"],
            "additionalProperties": false
        });
        let spec = GrammarSpec::new(schema_from_value(&schema).unwrap());
        assert!(accepts(&spec, "{\"kind\":\"cat\"}"));
        assert!(prefix_ok(&spec, "{\"kind\":\"cat\""));
        // No unseen declared key remains, so a comma would dead-end: rejected.
        assert!(!prefix_ok(&spec, "{\"kind\":\"cat\","));
        assert!(!prefix_ok(&spec, "{\"kind\":\"cat\",\"kind\":\"cat\"}"));
        // Duplicate keys are rejected even with additionalProperties true.
        let obj = GrammarSpec::json_object();
        assert!(!prefix_ok(&obj, "{\"a\":1,\"a\":2}"));
        assert!(accepts(&obj, "{\"a\":1,\"b\":2}"));
        // With an unseen declared key still available the comma is accepted.
        let two = GrammarSpec::new(
            schema_from_value(&json!({
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
                "additionalProperties": false
            }))
            .unwrap(),
        );
        assert!(prefix_ok(&two, "{\"a\":1,\"b\":2}"));
        assert!(accepts(&two, "{\"a\":1,\"b\":2}"));
        assert!(!prefix_ok(&two, "{\"a\":1,\"a\":2}"));
    }
}
