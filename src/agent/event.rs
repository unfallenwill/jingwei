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

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Record {
    RunStart {
        input: String,
        mode: String,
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
    },
    RunEnd {
        status: Status,
        steps: u32,
        duration_ms: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}
pub(super) type WriteRecord<'a> = dyn FnMut(&Record) -> crate::Result<()> + Send + 'a;
