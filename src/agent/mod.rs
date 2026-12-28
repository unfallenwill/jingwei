mod context;
mod event;
mod prompt;
use crate::{
    anthropic,
    message::{Msg, Show},
    tools::{self, Workspace},
    CancelToken, Error, ModelConfig, Result,
};
use context::Context;
use event::WriteRecord;
pub use event::{Record, Status};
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
    pub fn restore(&mut self, records: &[Record]) -> Result<bool> {
        self.context = Context::default();
        for r in records {
            self.context.apply(r)?
        }
        self.workspace.lock().unwrap().clear_reads();
        Ok(self.context.recover())
    }

    pub async fn run(
        &mut self,
        input: &str,
        mode: &str,
        token: &CancelToken,
        show: &Show<'_>,
        write: &mut WriteRecord<'_>,
    ) -> Result<String> {
        let started = Instant::now();
        let start = Record::RunStart {
            input: input.into(),
            mode: mode.into(),
        };
        write(&start)?;
        self.context.apply(&start)?;
        let mut steps = 0;
        let result = self.run_steps(&mut steps, token, show, write).await;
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

    async fn run_steps(
        &mut self,
        steps: &mut u32,
        token: &CancelToken,
        show: &Show<'_>,
        write: &mut WriteRecord<'_>,
    ) -> Result<String> {
        for step in 1..=self.config.max_turns {
            if token.is_cancelled() {
                return Err(Error::Interrupted);
            }
            *steps = step;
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
                return Ok(text);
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
            show(Msg::Note {
                sev: crate::Sev::Warn,
                text: "Trimmed earlier messages to fit context".into(),
            });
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
            show(Msg::Done);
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
        let input = call["input"].clone();
        let start = Instant::now();
        let (status, output, change) = if token.is_cancelled() {
            ("skipped", "cancelled before execution".into(), None)
        } else {
            let workspace = self.workspace.clone();
            let (tool, args, cancel) = (name.clone(), input.clone(), token.clone());
            // Wait for a definite write result even if cancellation arrives mid-edit.
            let result = tokio::task::spawn_blocking(move || {
                workspace.lock().unwrap().call(&tool, &args, &cancel)
            })
            .await
            .map_err(|_| Error::Msg("file operation failed; result unknown".into()))?;
            match result {
                Ok((out, change)) => ("ok", out, change),
                Err(e) => ("error", e, None),
            }
        };
        let event = Record::ToolResult {
            step,
            id,
            status: status.into(),
            duration_ms: ms(start),
            output: output.clone(),
            change,
        };
        write(&event)?;
        self.context.apply(&event)?;
        let summary = input["pattern"]
            .as_str()
            .or_else(|| input["path"].as_str())
            .unwrap_or_default()
            .to_string();
        let summary = if status == "ok" {
            summary
        } else {
            format!("{summary} ({status})")
        };
        show(Msg::Tool {
            name,
            summary,
            output,
        });
        Ok(())
    }
}
