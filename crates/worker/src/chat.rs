//! Chat templates and their output, in Rust (issue #11).
//!
//! The model's Jinja chat template (GGUF `tokenizer.chat_template`) is
//! rendered with minijinja, configured like Hugging Face's `transformers`
//! renders it, with the request's tools and thinking switches. The output is
//! parsed back into answer, reasoning and tool calls by [`Parser`], which
//! knows `<think>` blocks and the `<tool_call>` formats of the Qwen and
//! Hermes families: a JSON object, or Qwen3-Coder's XML-style
//! `<function=NAME><parameter=KEY>VALUE</parameter></function>`. Other
//! models' tool-call formats come back as plain text.
//!
//! No llama.cpp here: nothing to carry over when the backend changes.

#![forbid(unsafe_code)]

use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::{Map, Value as Json, json};

const TEMPLATE: &str = "chat";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";

/// Special tokens whose text the parser needs to see. Other special tokens
/// (`<|im_end|>`) are rendered as nothing, as in plain generation.
pub const TAGS: &[&str] = &[THINK_OPEN, THINK_CLOSE, CALL_OPEN, CALL_CLOSE];

/// A model's chat template, ready to render.
pub struct Template {
    env: Environment<'static>,
    bos: String,
    eos: String,
}

/// A rendered conversation.
#[derive(Debug, PartialEq)]
pub struct Rendered {
    pub prompt: String,
    /// The template opened a `<think>` block itself: the output starts
    /// inside it.
    pub thinking_open: bool,
    /// The request offered tools, so `<tool_call>` blocks are tool calls.
    pub tools: bool,
}

/// `json.dumps` with Python's default separators (`", "`, `": "`), as
/// `transformers`' `tojson` writes it. Not HTML-escaped, unlike minijinja's.
fn python_json(v: &Json, indent: Option<usize>) -> String {
    struct PyFormatter {
        indent: Option<Vec<u8>>,
        depth: usize,
        has_value: bool,
    }
    impl PyFormatter {
        fn newline<W: ?Sized + std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
            if let Some(ind) = &self.indent {
                w.write_all(b"\n")?;
                for _ in 0..self.depth {
                    w.write_all(ind)?;
                }
            }
            Ok(())
        }
    }
    impl serde_json::ser::Formatter for PyFormatter {
        fn begin_array<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            self.depth += 1;
            self.has_value = false;
            w.write_all(b"[")
        }
        fn end_array<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            self.depth -= 1;
            if self.has_value {
                self.newline(w)?;
            }
            w.write_all(b"]")
        }
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if !first {
                w.write_all(if self.indent.is_some() { b"," } else { b", " })?;
            }
            self.newline(w)
        }
        fn end_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            _: &mut W,
        ) -> std::io::Result<()> {
            self.has_value = true;
            Ok(())
        }
        fn begin_object<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            self.depth += 1;
            self.has_value = false;
            w.write_all(b"{")
        }
        fn end_object<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            self.depth -= 1;
            if self.has_value {
                self.newline(w)?;
            }
            w.write_all(b"}")
        }
        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if !first {
                w.write_all(if self.indent.is_some() { b"," } else { b", " })?;
            }
            self.newline(w)
        }
        fn begin_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
        ) -> std::io::Result<()> {
            w.write_all(b": ")
        }
        fn end_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            _: &mut W,
        ) -> std::io::Result<()> {
            self.has_value = true;
            Ok(())
        }
    }
    let mut out = Vec::new();
    let f = PyFormatter {
        indent: indent.map(|n| vec![b' '; n]),
        depth: 0,
        has_value: false,
    };
    let mut ser = serde_json::Serializer::with_formatter(&mut out, f);
    serde::Serialize::serialize(v, &mut ser).expect("JSON values always serialize");
    String::from_utf8(out).expect("serde_json writes UTF-8")
}

fn tojson(v: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    // accepted for Python compatibility; output is never ASCII-escaped or sorted
    let _: Option<bool> = kwargs.get("ensure_ascii")?;
    let _: Option<bool> = kwargs.get("sort_keys")?;
    let _: Option<Value> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    let j = serde_json::to_value(&v)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    Ok(Value::from_safe_string(python_json(&j, indent)))
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// `strftime_now(format)`, which some templates (Llama 3) use for the date.
/// Supports `%d %m %Y %y %b %B %H %M %S %%`, in UTC.
fn strftime_now(format: String) -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    strftime(secs, &format)
}

fn strftime(secs: i64, format: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    // days since the epoch to a civil date (Howard Hinnant's algorithm)
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y % 100)),
            Some('b') => out.push_str(&month[..3]),
            Some('B') => out.push_str(month),
            Some('H') => out.push_str(&format!("{:02}", tod / 3600)),
            Some('M') => out.push_str(&format!("{:02}", tod / 60 % 60)),
            Some('S') => out.push_str(&format!("{:02}", tod % 60)),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Messages as templates expect them: text content as a string, and tool
/// call arguments as objects (OpenAI sends them as JSON text).
fn template_messages(messages: &[Json]) -> Vec<Json> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if let Some(parts) = m.get("content").and_then(Json::as_array) {
                let text: String = parts
                    .iter()
                    .filter(|p| p["type"] == "text")
                    .filter_map(|p| p["text"].as_str())
                    .collect();
                m["content"] = json!(text);
            }
            if m.get("content").is_none_or(Json::is_null) {
                m["content"] = json!("");
            }
            if let Some(calls) = m.get_mut("tool_calls").and_then(Json::as_array_mut) {
                for c in calls {
                    let args = &mut c["function"]["arguments"];
                    if let Some(s) = args.as_str()
                        && let Ok(v) = serde_json::from_str::<Json>(s)
                    {
                        *args = v;
                    }
                }
            }
            m
        })
        .collect()
}

impl Template {
    /// `source` is the Jinja template; `bos` and `eos` the text of the
    /// model's BOS and EOS tokens, which templates may print.
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Template, String> {
        let mut env = Environment::new();
        // as transformers renders chat templates
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| e.to_string())?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_template_owned(TEMPLATE, source.to_string())
            .map_err(|e| format!("the chat template doesn't parse: {e}"))?;
        Ok(Template {
            env,
            bos: bos.into(),
            eos: eos.into(),
        })
    }

    /// Render an OpenAI-shaped request: `messages`, and optionally `tools`,
    /// `enable_thinking`, `reasoning_effort` and `chat_template_kwargs`.
    pub fn render(&self, req: &Json) -> Result<Rendered, String> {
        let messages = req["messages"]
            .as_array()
            .ok_or("the chat request has no messages")?;
        let tools: Vec<Json> = req
            .get("tools")
            .and_then(Json::as_array)
            .cloned()
            .unwrap_or_default();
        let mut ctx = Map::new();
        if let Some(Json::Object(kw)) = req.get("chat_template_kwargs") {
            ctx.extend(kw.clone());
        }
        ctx.insert("messages".into(), json!(template_messages(messages)));
        if !tools.is_empty() {
            ctx.insert("tools".into(), json!(tools));
        }
        ctx.insert("add_generation_prompt".into(), json!(true));
        ctx.insert("bos_token".into(), json!(self.bos));
        ctx.insert("eos_token".into(), json!(self.eos));
        // "none"/"off" mean no thinking (llama-server does the same)
        let effort = req.get("reasoning_effort").and_then(Json::as_str);
        if matches!(effort, Some("none" | "off")) {
            ctx.insert("enable_thinking".into(), json!(false));
        } else if let Some(e) = effort {
            ctx.insert("reasoning_effort".into(), json!(e));
        }
        if let Some(b) = req.get("enable_thinking").and_then(Json::as_bool) {
            ctx.insert("enable_thinking".into(), json!(b));
        }
        let t = self.env.get_template(TEMPLATE).map_err(|e| e.to_string())?;
        let prompt = t
            .render(Value::from(Serde(Json::Object(ctx))))
            .map_err(|e| format!("rendering the chat template: {e}"))?;
        let thinking_open = prompt.trim_end().ends_with(THINK_OPEN);
        Ok(Rendered {
            prompt,
            thinking_open,
            tools: !tools.is_empty(),
        })
    }
}

/// A tool call the model made.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON text.
    pub arguments: String,
}

/// Parsed output, as it streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Out {
    Content(String),
    Reasoning(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Content,
    Reasoning,
    Call,
}

/// Splits generated text into answer, reasoning and tool calls as it comes.
/// Text that might be the start of a tag is held back until it's known.
pub struct Parser {
    state: State,
    held: String,
    tools: bool,
    calls: Vec<ToolCall>,
    seen_content: bool,
    seen_reasoning: bool,
}

/// The length of the longest suffix of `s` that is a proper prefix of one
/// of `tags`: text to hold back in case the tag completes.
fn partial_tag(s: &str, tags: &[&str]) -> usize {
    tags.iter()
        .flat_map(|t| (1..t.len()).rev().map(move |n| &t[..n]))
        .filter(|p| s.ends_with(p))
        .map(str::len)
        .max()
        .unwrap_or(0)
}

/// One `<tool_call>` block's body: `{"name": ..., "arguments": {...}}`, or
/// `<function=NAME><parameter=KEY>VALUE</parameter>...</function>`.
fn parse_call(body: &str) -> Option<(String, String)> {
    let body = body.trim();
    if body.starts_with('{') {
        let v: Json = serde_json::from_str(body).ok()?;
        let name = v["name"].as_str()?.to_string();
        let args = match v.get("arguments").or_else(|| v.get("parameters")) {
            Some(Json::String(s)) => s.clone(),
            Some(a) => a.to_string(),
            None => "{}".into(),
        };
        return Some((name, args));
    }
    let rest = body.strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let mut args = Map::new();
    while let Some(start) = rest.find("<parameter=") {
        let after = &rest[start + "<parameter=".len()..];
        let (key, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        // a JSON value where it is one (numbers, objects), else the text
        let v = serde_json::from_str::<Json>(value).unwrap_or_else(|_| json!(value));
        args.insert(key.trim().to_string(), v);
        rest = after;
    }
    Some((name.trim().to_string(), Json::Object(args).to_string()))
}

impl Parser {
    pub fn new(r: &Rendered) -> Parser {
        Parser {
            state: if r.thinking_open {
                State::Reasoning
            } else {
                State::Content
            },
            held: String::new(),
            tools: r.tools,
            calls: Vec::new(),
            seen_content: false,
            seen_reasoning: false,
        }
    }

    fn tags(&self) -> &'static [&'static str] {
        match (self.state, self.tools) {
            (State::Reasoning, _) => &[THINK_CLOSE],
            (State::Call, _) => &[CALL_CLOSE],
            (State::Content, true) => &[THINK_OPEN, CALL_OPEN],
            (State::Content, false) => &[THINK_OPEN],
        }
    }

    fn push_out(&mut self, out: &mut Vec<Out>, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Reasoning => {
                // nor is the newline after <think>
                let text = if self.seen_reasoning {
                    text
                } else {
                    text.trim_start()
                };
                if !text.is_empty() {
                    self.seen_reasoning = true;
                    out.push(Out::Reasoning(text.into()));
                }
            }
            State::Content => {
                // the blank lines between </think> and the answer aren't content
                let text = if self.seen_content {
                    text
                } else {
                    text.trim_start()
                };
                if !text.is_empty() {
                    self.seen_content = true;
                    out.push(Out::Content(text.into()));
                }
            }
            State::Call => unreachable!("call bodies are buffered"),
        }
    }

    /// Feed more generated text; what can be released now.
    pub fn feed(&mut self, text: &str) -> Vec<Out> {
        self.held.push_str(text);
        let mut out = Vec::new();
        loop {
            let tags = self.tags();
            let found = tags
                .iter()
                .filter_map(|t| self.held.find(t).map(|i| (i, *t)))
                .min_by_key(|(i, _)| *i);
            match (self.state, found) {
                (State::Call, Some((i, tag))) => {
                    let body = self.held[..i].to_string();
                    self.held.drain(..i + tag.len());
                    self.end_call(&body, &mut out);
                    self.state = State::Content;
                }
                (State::Call, None) => return out,
                (_, Some((i, tag))) => {
                    let before = self.held[..i].to_string();
                    self.push_out(&mut out, &before);
                    self.held.drain(..i + tag.len());
                    self.state = match tag {
                        THINK_OPEN => State::Reasoning,
                        CALL_OPEN => State::Call,
                        _ => State::Content,
                    };
                }
                (_, None) => {
                    let keep = partial_tag(&self.held, tags);
                    let release = self.held[..self.held.len() - keep].to_string();
                    self.held.drain(..self.held.len() - keep);
                    self.push_out(&mut out, &release);
                    return out;
                }
            }
        }
    }

    fn end_call(&mut self, body: &str, out: &mut Vec<Out>) {
        match parse_call(body) {
            // the API layer gives it a unique id
            Some((name, arguments)) => self.calls.push(ToolCall {
                id: String::new(),
                name,
                arguments,
            }),
            // not a call after all: show it as it was written
            None => {
                self.state = State::Content;
                let text = format!("{CALL_OPEN}{body}{CALL_CLOSE}");
                self.push_out(out, &text);
            }
        }
    }

    /// The end of the output: release what's held, and the tool calls.
    pub fn finish(&mut self) -> (Vec<Out>, Vec<ToolCall>) {
        let held = std::mem::take(&mut self.held);
        let mut out = Vec::new();
        match self.state {
            // cut off mid-call (max tokens, or no closing tag): use it if it parses
            State::Call => self.end_call(&held, &mut out),
            _ => self.push_out(&mut out, &held),
        }
        (out, std::mem::take(&mut self.calls))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen3's template, shortened to the parts that matter here.
    const QWEN: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n# Tools\n<tools>' }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools><|im_end|>\n" }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == "assistant" and message.tool_calls %}
        {{- '<|im_start|>assistant' }}
        {%- for tool_call in message.tool_calls %}
            {{- '\n<tool_call>\n{"name": "' }}
            {{- tool_call.function.name }}
            {{- '", "arguments": ' }}
            {%- if tool_call.function.arguments is string %}
                {{- tool_call.function.arguments }}
            {%- else %}
                {{- tool_call.function.arguments | tojson }}
            {%- endif %}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\n' + message.content.strip() + '<|im_end|>' + '\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}"#;

    fn t() -> Template {
        Template::new(QWEN, "", "<|im_end|>").unwrap()
    }

    #[test]
    fn renders_tools_and_tool_calls_like_transformers() {
        let r = t()
            .render(&json!({
                "messages": [
                    { "role": "user", "content": "read a.rs" },
                    { "role": "assistant", "content": null, "tool_calls": [
                        { "id": "c1", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" } }
                    ] },
                    { "role": "tool", "content": "fn main() {}" }
                ],
                "tools": [{ "type": "function", "function": { "name": "read_file", "parameters": { "type": "object" } } }]
            }))
            .unwrap();
        assert!(r.tools);
        assert!(r.prompt.contains(r#"{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}"#), "{}", r.prompt);
        assert!(
            r.prompt
                .contains(r#"{"name": "read_file", "arguments": {"path": "a.rs"}}"#),
            "{}",
            r.prompt
        );
        assert!(r.prompt.contains("<tools>\n{\"type\""), "{}", r.prompt);
        assert!(
            r.prompt
                .ends_with("<|im_start|>tool\nfn main() {}<|im_end|>\n<|im_start|>assistant\n"),
            "{}",
            r.prompt
        );
        assert!(!r.thinking_open);
    }

    #[test]
    fn reasoning_effort_none_turns_thinking_off() {
        let r = t()
            .render(&json!({ "messages": [{ "role": "user", "content": "hi" }], "reasoning_effort": "none" }))
            .unwrap();
        assert!(r.prompt.contains("<think>\n\n</think>"), "{}", r.prompt);
        // the block is closed, so the output starts as the answer
        assert!(!r.thinking_open);
    }

    #[test]
    fn template_errors_are_reported() {
        let bad = Template::new("{{ raise_exception('no system role') }}", "", "").unwrap();
        let e = bad.render(&json!({ "messages": [] })).unwrap_err();
        assert!(e.contains("no system role"), "{e}");
        assert!(Template::new("{% if %}", "", "").is_err());
    }

    fn run(r: &Rendered, pieces: &[&str]) -> (String, String, Vec<ToolCall>) {
        let mut p = Parser::new(r);
        let (mut content, mut reasoning) = (String::new(), String::new());
        let mut take = |outs: Vec<Out>| {
            for o in outs {
                match o {
                    Out::Content(s) => content.push_str(&s),
                    Out::Reasoning(s) => reasoning.push_str(&s),
                }
            }
        };
        for piece in pieces {
            take(p.feed(piece));
        }
        let (outs, calls) = p.finish();
        take(outs);
        (content, reasoning, calls)
    }

    fn rendered(thinking_open: bool, tools: bool) -> Rendered {
        Rendered {
            prompt: String::new(),
            thinking_open,
            tools,
        }
    }

    #[test]
    fn separates_thinking_from_the_answer_across_pieces() {
        let (c, r, calls) = run(
            &rendered(false, false),
            &["<th", "ink>17 * 23", " = 391.</th", "ink>\n\n391"],
        );
        assert_eq!((c.as_str(), r.as_str()), ("391", "17 * 23 = 391."));
        assert!(calls.is_empty());
        // a template that opens the block itself
        let (c, r, _) = run(&rendered(true, false), &["hmm", "</think>", "yes"]);
        assert_eq!((c.as_str(), r.as_str()), ("yes", "hmm"));
        // a lone '<' that isn't a tag still comes out
        let (c, _, _) = run(&rendered(false, false), &["a <", " b"]);
        assert_eq!(c, "a < b");
    }

    #[test]
    fn parses_json_and_xml_tool_calls() {
        let (c, _, calls) = run(
            &rendered(false, true),
            &[
                "Let me look.\n<tool",
                "_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>",
                "\n<tool_call>\n<function=grep>\n<parameter=pattern>\nfn main\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(c.trim(), "Let me look.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments, r#"{"pattern":"fn main","limit":5}"#);
    }

    #[test]
    fn tool_call_text_without_tools_or_unparseable_stays_text() {
        let (c, _, calls) = run(&rendered(false, false), &["<tool_call>x</tool_call>"]);
        assert_eq!(c, "<tool_call>x</tool_call>");
        assert!(calls.is_empty());
        let (c, _, calls) = run(&rendered(false, true), &["<tool_call>not json</tool_call>"]);
        assert_eq!(c, "<tool_call>not json</tool_call>");
        assert!(calls.is_empty());
        // cut off before the closing tag, but complete enough to use
        let (_, _, calls) = run(
            &rendered(false, true),
            &["<tool_call>{\"name\": \"ls\", \"arguments\": {}}"],
        );
        assert_eq!(calls[0].name, "ls");
    }

    #[test]
    fn python_style_json_and_dates() {
        assert_eq!(
            python_json(&json!({ "a": [1, 2], "b": "<x>" }), None),
            r#"{"a": [1, 2], "b": "<x>"}"#
        );
        assert_eq!(python_json(&json!({ "a": 1 }), Some(2)), "{\n  \"a\": 1\n}");
        // 2026-12-12 01:02:03 UTC
        assert_eq!(
            strftime(1_797_037_323, "%d %b %Y %H:%M:%S"),
            "12 Dec 2026 01:02:03"
        );
    }
}
