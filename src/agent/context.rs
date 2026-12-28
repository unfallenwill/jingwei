use super::Record;
use serde_json::{json, Value};

/// Only complete assistant / tool-result pairs enter the model context.
#[derive(Default)]
pub(super) struct Context {
    pub(super) messages: Vec<Value>,
    pending: Vec<String>,
    results: Vec<Value>,
}
impl Context {
    pub fn apply(&mut self, r: &Record) -> crate::Result<()> {
        let invalid = || crate::Error::Msg("invalid conversation record".into());
        match r {
            Record::Trim { first, count } => {
                let end = first
                    .checked_add(*count)
                    .filter(|n| *n <= self.messages.len())
                    .ok_or_else(invalid)?;
                self.messages.drain(*first..end);
            }
            Record::RunStart { input, .. } => {
                self.recover();
                self.messages.push(json!({"role":"user","content":input}));
            }
            Record::Response { content, .. } if !content.is_empty() => {
                if !self.pending.is_empty() {
                    return Err(invalid());
                }
                let mut ids = vec![];
                for b in content.iter().filter(|b| b["type"] == "tool_use") {
                    let id = b["id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or_else(invalid)?
                        .to_owned();
                    if ids.contains(&id) {
                        return Err(invalid());
                    }
                    ids.push(id)
                }
                self.pending = ids;
                self.messages
                    .push(json!({"role":"assistant","content":content}));
            }
            Record::ToolResult {
                id, status, output, ..
            } => {
                if self.pending.get(self.results.len()) != Some(id) {
                    return Err(invalid());
                }
                self.result(id, status != "ok", output)
            }
            _ => (),
        }
        Ok(())
    }
    fn result(&mut self, id: &str, error: bool, output: &str) {
        self.results
            .push(json!({"type":"tool_result","tool_use_id":id,"content":output,"is_error":error}));
        if self.results.len() == self.pending.len() {
            self.messages
                .push(json!({"role":"user","content":std::mem::take(&mut self.results)}));
            self.pending.clear();
        }
    }
    pub fn recover(&mut self) -> bool {
        let missing = self.pending[self.results.len()..].to_vec();
        for id in &missing {
            self.result(
                id,
                true,
                "Result unknown after interruption. Read files before making changes.",
            )
        }
        !missing.is_empty()
    }

    // Drop whole older tasks first, then complete call/result pairs within
    // the latest task. Keep the current user request and newest result.
    pub fn trim(&self, budget: usize) -> Option<Record> {
        let sizes = self
            .messages
            .iter()
            .map(|m| serde_json::to_vec(m).unwrap().len() + 1)
            .collect::<Vec<_>>();
        let mut size = sizes.iter().sum::<usize>();
        if size <= budget {
            return None;
        }
        let latest = self
            .messages
            .iter()
            .rposition(|m| m["content"].is_string())
            .unwrap_or(0);
        if latest > 0 {
            let mut count = 0;
            for (i, _) in self.messages.iter().enumerate().take(latest) {
                size -= sizes[i];
                if self.messages[i + 1]["content"].is_string() {
                    count = i + 1;
                    if size <= budget {
                        break;
                    }
                }
            }
            return Some(Record::Trim { first: 0, count });
        }
        let mut count = 0;
        while size > budget && count + 4 < self.messages.len() {
            size -= sizes[count + 1] + sizes[count + 2];
            count += 2;
        }
        (count > 0).then_some(Record::Trim { first: 1, count })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn start(s: &str) -> Record {
        Record::RunStart {
            input: s.into(),
            mode: "plain".into(),
        }
    }
    fn response(id: &str) -> Record {
        Record::Response {
            step: 1,
            attempt: 1,
            duration_ms: 10,
            content: vec![json!({"type":"tool_use","id":id,"name":"Edit","input":{}})],
            usage: json!({}),
            stop_reason: "tool_use".into(),
        }
    }
    #[test]
    fn replay_preserves_pairing_through_trim_and_interruption() {
        let mut c = Context::default();
        c.apply(&start("prior")).unwrap();
        c.apply(&start("current")).unwrap();
        c.apply(&response("a")).unwrap();
        assert!(c.recover());
        assert_eq!(c.messages[3]["content"][0]["is_error"], true);
        c.apply(&response("b")).unwrap();
        c.apply(&Record::ToolResult {
            step: 1,
            id: "b".into(),
            status: "ok".into(),
            duration_ms: 2,
            output: "done".into(),
            change: None,
            error_kind: None,
            read_path: None,
        })
        .unwrap();
        while let Some(r) = c.trim(1) {
            c.apply(&r).unwrap()
        }
        assert_eq!(c.messages.len(), 3);
        assert_eq!(c.messages[0]["content"], "current");
        assert_eq!(c.messages[1]["content"][0]["id"], "b");
        assert_eq!(c.messages[2]["content"][0]["tool_use_id"], "b");
        assert!(c
            .apply(&Record::Trim {
                first: usize::MAX,
                count: 4
            })
            .is_err());
    }
}
