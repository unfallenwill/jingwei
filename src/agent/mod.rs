mod context;
mod input;
mod prompt;
use crate::{
    anthropic,
    tools::{self, Workspace},
    trace::{Progress, Show, WriteRecord},
    CancelToken, Error, ModelConfig, Result,
};
use crate::{Record, Status};
use context::Context;
pub use input::{input_channel, InputReceiver, InputSender};
use serde_json::Value;
use std::{path::Path, sync::Arc, time::Instant};

pub struct Agent {
    config: ModelConfig,
    system: String,
    context: Context,
    workspace: Arc<std::sync::Mutex<Workspace>>,
}
fn ms(t: Instant) -> u64 {
    t.elapsed().as_millis() as u64
}

impl Agent {
    pub fn new(root: &Path, config: &ModelConfig) -> Result<Self> {
        let workspace = Workspace::new(root)?;
        let mut system = prompt::SYSTEM.to_string();
        let instructions = workspace
            .instructions()
            .map_err(|e| Error::Msg(format!("AGENTS.md: {e}")))?;
        if !instructions.is_empty() {
            system.push_str("\n\nProject instructions (AGENTS.md)\n");
            system.push_str(&instructions)
        }
        Ok(Self {
            config: config.clone(),
            system,
            context: Context::default(),
            workspace: Arc::new(std::sync::Mutex::new(workspace)),
        })
    }
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    pub fn prompt_id(&self) -> String {
        crate::digest(self.system.as_bytes())
    }
    pub fn restore(&mut self, records: &[crate::Entry]) -> Result<bool> {
        self.context = Context::default();
        for r in records {
            self.context.apply(&r.record)?
        }
        self.workspace.lock().unwrap().clear_reads();
        Ok(self.context.recover())
    }

    /// Run one task. Messages from `inbox` join the conversation before the
    /// next model turn, after all tool calls from the previous turn resolve.
    pub async fn run(
        &mut self,
        input: &str,
        mode: &str,
        inbox: Option<InputReceiver>,
        token: &CancelToken,
        show: &Show<'_>,
        write: &mut WriteRecord<'_>,
    ) -> Result<String> {
        let started = Instant::now();
        let start = Record::RunStart { mode: mode.into() };
        write(&start)?;
        self.context.apply(&start)?;
        self.user_message(input.into(), write)?;
        let mut steps = 0;
        let result = self.run_steps(&mut steps, inbox, token, show, write).await;
        let status = match &result {
            Ok(_) => Status::Completed,
            Err(Error::Interrupted) => Status::Cancelled,
            Err(Error::MaxTurns) => Status::MaxTurns,
            Err(_) => Status::Failed,
        };
        write(&Record::RunEnd {
            status,
            steps,
            duration_ms: ms(started),
            error: result.as_ref().err().map(ToString::to_string),
        })?;
        result
    }

    fn user_message(&mut self, input: String, write: &mut WriteRecord<'_>) -> Result<()> {
        let event = Record::UserMessage { input };
        write(&event)?;
        self.context.apply(&event)
    }

    async fn run_steps(
        &mut self,
        steps: &mut u32,
        inbox: Option<InputReceiver>,
        token: &CancelToken,
        show: &Show<'_>,
        write: &mut WriteRecord<'_>,
    ) -> Result<String> {
        for step in 1..=self.config.max_turns {
            if token.is_cancelled() {
                return Err(Error::Interrupted);
            }
            *steps = step;
            if let Some(rx) = &inbox {
                for input in rx.drain() {
                    self.user_message(input, write)?;
                }
            }
            let response = self.request(step, token, show, write).await?;
            if response.stop_reason == "max_tokens" {
                self.context.recover();
                return Err(Error::Msg("model output truncated at max_tokens".into()));
            }
            let calls: Vec<_> = response
                .content
                .iter()
                .filter(|v| v["type"] == "tool_use")
                .collect();
            if calls.is_empty() {
                let text = response
                    .content
                    .iter()
                    .filter_map(|v| v["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                if text.is_empty() {
                    return Err(Error::Msg("empty model answer".into()));
                }
                if inbox.as_ref().is_none_or(InputReceiver::close_if_empty) {
                    return Ok(text);
                }
                continue;
            }
            for call in calls {
                self.execute(step, call, token, show, write).await?;
            }
            if token.is_cancelled() {
                return Err(Error::Interrupted);
            }
        }
        Err(Error::MaxTurns)
    }

    async fn request(
        &mut self,
        step: u32,
        token: &CancelToken,
        show: &Show<'_>,
        write: &mut WriteRecord<'_>,
    ) -> Result<anthropic::Response> {
        while let Some(trim) = self
            .context
            .trim((self.config.context_size as usize).saturating_mul(3))
        {
            write(&trim)?;
            self.context.apply(&trim)?;
        }
        let messages = &self.context.messages;
        let mut body = anthropic::body(&self.config, &self.system, messages);
        body["tools"] = Value::Array(tools::schemas());
        let bytes = Arc::new(serde_json::to_vec(&body)?);
        let mut attempt = 1;
        loop {
            write(&Record::Request {
                step,
                attempt,
                messages: messages.len(),
                input_bytes: bytes.len(),
            })?;
            let start = Instant::now();
            let result = anthropic::request(&self.config, bytes.clone(), token, show).await;

            match result {
                Ok(r) => {
                    let event = Record::Response {
                        step,
                        attempt,
                        duration_ms: ms(start),
                        content: r.content.clone(),
                        usage: r.usage.clone(),
                        stop_reason: r.stop_reason.clone(),
                    };
                    self.context.apply(&event)?;
                    write(&event)?;
                    return Ok(r);
                }
                Err((e, retry)) => {
                    write(&Record::RequestError {
                        step,
                        attempt,
                        duration_ms: ms(start),
                        error: e.to_string(),
                    })?;
                    if !retry || attempt >= 3 {
                        return Err(e);
                    }
                    show(Progress::Retrying {
                        attempt: attempt + 1,
                        limit: 3,
                    });
                    tokio::select! {
                        _=token.cancelled()=>return Err(Error::Interrupted),
                        _=tokio::time::sleep(std::time::Duration::from_millis(250*attempt as u64))=>()
                    }
                    attempt += 1;
                }
            }
        }
    }
    async fn execute(
        &mut self,
        step: u32,
        call: &Value,
        token: &CancelToken,
        show: &Show<'_>,
        write: &mut WriteRecord<'_>,
    ) -> Result<()> {
        let id = call["id"]
            .as_str()
            .ok_or_else(|| Error::Msg("missing tool id".into()))?
            .to_owned();
        let name = call["name"].as_str().unwrap_or_default().to_string();
        let start = Instant::now();
        let mut error_kind = None;
        let mut read_path = None;
        let (status, output, change) = if token.is_cancelled() {
            ("skipped", "cancelled before execution".into(), None)
        } else {
            show(Progress::ToolStarted(id.clone()));
            let workspace = self.workspace.clone();
            let (args, cancel) = (call["input"].clone(), token.clone());
            // A cancelled edit must still report the actual write outcome.
            let result = tokio::task::spawn_blocking(move || {
                workspace.lock().unwrap().call(&name, &args, &cancel)
            })
            .await;
            match result {
                Ok(Ok((output, change, path))) => {
                    read_path = path;
                    ("ok", output, change)
                }
                Ok(Err(e)) => {
                    error_kind = e.kind.map(str::to_owned);
                    ("error", e.text, None)
                }
                Err(_) => {
                    error_kind = Some("unknown".into());
                    (
                        "error",
                        "file operation failed; result unknown".into(),
                        None,
                    )
                }
            }
        };
        let event = Record::ToolResult {
            step,
            id,
            status: status.into(),
            duration_ms: ms(start),
            output,
            change,
            error_kind,
            read_path,
        };
        write(&event)?;
        self.context.apply(&event)?;
        if matches!(&event,Record::ToolResult{error_kind:Some(k),..} if k=="unknown") {
            return Err(Error::Msg("file operation failed; result unknown".into()));
        }
        Ok(())
    }
}
