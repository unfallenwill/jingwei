use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Completed,
    Failed,
    Cancelled,
    MaxTurns,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Record {
    RunStart {
        mode: String,
    },
    UserMessage {
        input: String,
    },
    Trim {
        first: usize,
        count: usize,
    },
    Request {
        step: u32,
        attempt: u32,
        messages: usize,
        input_bytes: usize,
    },
    RequestError {
        step: u32,
        attempt: u32,
        duration_ms: u64,
        error: String,
    },
    Response {
        step: u32,
        attempt: u32,
        duration_ms: u64,
        content: Vec<Value>,
        usage: Value,
        stop_reason: String,
    },
    ToolResult {
        step: u32,
        id: String,
        status: String,
        duration_ms: u64,
        output: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        change: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_kind: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        read_path: Option<String>,
    },
    RunEnd {
        status: Status,
        steps: u32,
        duration_ms: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Entry {
    pub seq: u64,
    pub run_id: u64,
    pub time_ms: u64,
    #[serde(flatten)]
    pub record: Record,
}

#[derive(Debug, Clone)]
pub enum Progress {
    Thinking,
    Text(String),
    ToolStarted(String),
    Retrying { attempt: u32, limit: u32 },
}
pub(crate) type Show<'a> = dyn Fn(Progress) + Send + Sync + 'a;
pub(crate) type WriteRecord<'a> = dyn FnMut(&Record) -> crate::Result<()> + Send + 'a;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl Usage {
    /// Read Anthropic token counters.
    pub fn from_value(v: &Value) -> Self {
        let g = |k: &str| v[k].as_u64().unwrap_or(0);
        Self {
            input: g("input_tokens"),
            output: g("output_tokens"),
            cache_read: g("cache_read_input_tokens"),
            cache_write: g("cache_creation_input_tokens"),
        }
    }
    /// Everything the model read this request: plain input plus cache traffic.
    pub fn context_in(&self) -> u64 {
        self.input + self.cache_read + self.cache_write
    }
    pub fn add(&mut self, o: &Usage) {
        self.input += o.input;
        self.output += o.output;
        self.cache_read += o.cache_read;
        self.cache_write += o.cache_write;
    }
}
