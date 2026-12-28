use serde_json::Value;
/// Severity of a note row (warnings scroll with the transcript).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sev {
    Warn,
    Err,
}
#[derive(Clone, Debug)]
pub enum Msg {
    /// A dim information line (the banner).
    Banner(String),
    /// The user's task is being worked on: echoed, status bar starts.
    TaskBegin(String),
    /// The run finished (normally, or interrupted).
    TaskEnd,
    /// Streamed answer text; may carry partial lines and newlines. The
    /// final chunk of a turn need not end in `\n` — frontends land it on
    /// `Done`.
    Text(String),
    /// Streamed reasoning delta — folded away, never shown inline.
    Think(String),
    /// The reasoning block closed: fold it into a marker.
    ThinkEnd,
    /// A tool call completed: name, argument summary, full output.
    Tool {
        name: String,
        summary: String,
        output: String,
    },
    /// A warning or error line.
    Note { sev: Sev, text: String },
    /// The latest request's usage (replaces the live turn, and opens the
    /// reading this request's `Done` will close).
    Usage(Usage),
    /// Streaming output-token count (ticks up while text flows) — the
    /// refinement of the reading the last `Usage` opened.
    OutTokens(u64),
    /// The request finished: close its usage reading (fold it into the
    /// session totals exactly once).
    Done,
}
/// Token usage of one API request — or session totals. Part of the [`Msg`]
/// contract, so it lives with it.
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

/// UI progress is transient. Only complete protocol events become records.
pub(crate) type Show<'a> = dyn Fn(Msg) + Send + Sync + 'a;
