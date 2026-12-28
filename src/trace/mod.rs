//! Confirmed execution facts. No terminal or persistence policy.
mod event;
use crate::Redactor;
pub use event::*;
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(crate) fn redact(v: &mut Value, key: &Redactor) {
    match v {
        Value::String(text) => key.apply(text),
        Value::Array(a) => a.iter_mut().for_each(|x| redact(x, key)),
        Value::Object(o) => o.values_mut().for_each(|x| redact(x, key)),
        _ => (),
    }
}

pub struct Sequence {
    seq: u64,
    run: u64,
}
impl Sequence {
    pub fn resume(last: Option<&Entry>) -> Self {
        Self {
            seq: last.map_or(1, |e| e.seq),
            run: last.map_or(0, |e| e.run_id),
        }
    }
    pub fn entry(&mut self, record: &Record, keys: &Redactor) -> Entry {
        if matches!(record, Record::RunStart { .. }) {
            self.run += 1;
        }
        self.seq += 1;
        let mut record = record.clone();
        match &mut record {
            Record::UserMessage { input } => keys.apply(input),
            Record::RequestError { error, .. }
            | Record::RunEnd {
                error: Some(error), ..
            } => keys.apply(error),
            Record::ToolResult {
                output,
                change,
                read_path,
                ..
            } => {
                keys.apply(output);
                if let Some(v) = change {
                    redact(v, keys)
                }
                if let Some(p) = read_path {
                    keys.apply(p)
                }
            }
            Record::Response { content, .. } => {
                for block in content {
                    for key in ["text", "thinking", "input", "name"] {
                        if let Some(v) = block.get_mut(key) {
                            redact(v, keys)
                        }
                    }
                }
            }
            _ => (),
        }
        Entry {
            seq: self.seq,
            run_id: self.run,
            time_ms: now(),
            record,
        }
    }
}

pub fn tool_label(call: &Value) -> String {
    let args = &call["input"];
    let target = args["pattern"]
        .as_str()
        .or_else(|| args["path"].as_str())
        .unwrap_or_default();
    format!("{} {}", call["name"].as_str().unwrap_or("?"), target).replace(char::is_control, " ")
}

use std::{collections::HashMap, sync::Arc};

/// A logical operation references its start (or a response block) and outcome.
#[derive(Debug, Clone)]
pub struct Item {
    pub start: usize,
    pub block: Option<usize>,
    pub end: Option<usize>,
    pub elapsed_ms: u64,
}
#[derive(Debug, Default, Clone)]
pub struct Trace {
    pub header: Value,
    pub entries: Vec<Arc<Entry>>,
    pub items: Vec<Item>,
    started: u64,
    request: Option<usize>,
    calls: HashMap<String, usize>,
}
impl Trace {
    pub fn block(&self, item: &Item) -> Option<&Value> {
        let Record::Response { content, .. } = &self.entries[item.start].record else {
            return None;
        };
        content.get(item.block?)
    }
    pub fn call(&self, id: &str) -> Option<&Value> {
        self.block(&self.items[*self.calls.get(id)?])
    }
    pub fn push(&mut self, e: Arc<Entry>) {
        let start = self.entries.len();
        if matches!(e.record, Record::RunStart { .. }) {
            self.started = e.time_ms;
            self.calls.clear();
            self.request = None;
        }
        let item = Item {
            start,
            block: None,
            end: None,
            elapsed_ms: e.time_ms.saturating_sub(self.started),
        };
        match &e.record {
            Record::Request { .. } => {
                self.request = Some(self.items.len());
                self.calls.clear();
                self.items.push(item);
            }
            Record::RequestError { step, attempt, .. } | Record::Response { step, attempt, .. } => {
                if let Some(i) = self.request.take() {
                    let req = &self.entries[self.items[i].start];
                    if req.run_id == e.run_id
                        && matches!(&req.record,Record::Request{step:s,attempt:a,..} if s==step&&a==attempt)
                    {
                        self.items[i].end = Some(start);
                    }
                }
                if let Record::Response { content, .. } = &e.record {
                    for (n, b) in content.iter().enumerate() {
                        if b["type"] == "tool_use" {
                            if let Some(id) = b["id"].as_str() {
                                self.calls.insert(id.into(), self.items.len());
                            }
                        } else if b.get("text").is_none() && b.get("thinking").is_none() {
                            continue;
                        }
                        self.items.push(Item {
                            block: Some(n),
                            ..item
                        });
                    }
                }
            }
            Record::ToolResult {
                id,
                step,
                duration_ms,
                ..
            } => {
                if let Some(&i) = self.calls.get(id) {
                    let call = &self.entries[self.items[i].start];
                    if call.run_id == e.run_id
                        && matches!(&call.record,Record::Response{step:s,..} if s==step)
                    {
                        self.items[i].end = Some(start);
                        self.items[i].elapsed_ms = item.elapsed_ms.saturating_sub(*duration_ms);
                    }
                }
            }
            _ => self.items.push(item),
        }
        self.entries.push(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn reused_ids_pair_with_their_own_attempts() {
        let mut trace = Trace::default();
        for run in 1..=2 {
            for mut row in [
                json!({"type":"run_start","mode":"plain"}),
                json!({"type":"user_message","input":"task"}),
                json!({"type":"request","step":1,"attempt":1,"messages":1,"input_bytes":20}),
                json!({"type":"request_error","step":1,"attempt":1,"duration_ms":8,"error":"429"}),
                json!({"type":"request","step":1,"attempt":2,"messages":1,"input_bytes":20}),
                json!({"type":"response","step":1,"attempt":2,"duration_ms":20,"content":[{"type":"tool_use","id":"call","name":"Read","input":{"path":"a"}}],"usage":{},"stop_reason":"tool_use"}),
                json!({"type":"tool_result","step":1,"id":"call","duration_ms":3,"status":"ok","output":"body"}),
                json!({"type":"run_end","status":"max_turns","steps":1,"duration_ms":35}),
            ] {
                row["run_id"] = json!(run);
                row["seq"] = json!(trace.entries.len() + 2);
                row["time_ms"] = json!(trace.entries.len() * 10);
                trace.push(Arc::new(serde_json::from_value(row).unwrap()));
            }
        }
        assert_eq!(trace.items.len(), 12);
        for (n, item) in trace.items.chunks(6).enumerate() {
            assert_eq!(item[0].elapsed_ms, 0);
            assert_eq!(item[2].end, Some(8 * n + 3));
            assert_eq!(item[3].end, Some(8 * n + 5));
            assert_eq!(item[4].end, Some(8 * n + 6));
            assert_eq!(item[4].elapsed_ms, 57);
        }
    }
}
