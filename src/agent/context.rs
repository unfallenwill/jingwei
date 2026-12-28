use super::Record;
use serde_json::{json, Value};

/// Only complete assistant / tool-result pairs enter the model context.
#[derive(Default)]
pub(super) struct Context {
    pub(super) messages: Vec<Value>,
    // Indices in messages. A run can contain any number of user messages.
    run_starts: Vec<usize>,
    tool_pairs: Vec<usize>, // completed pairs in the current run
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
                let mut next = *first;
                for range in self.removable() {
                    if range.start != next || range.end > end {
                        break;
                    }
                    next = range.end;
                }
                if !self.pending.is_empty() || *count == 0 || next != end {
                    return Err(invalid());
                }
                self.messages.drain(*first..end);
                for indices in [&mut self.run_starts, &mut self.tool_pairs] {
                    indices.retain(|i| !(*first..end).contains(i));
                    for i in indices.iter_mut().filter(|i| **i >= end) {
                        *i -= count;
                    }
                }
            }
            Record::RunStart { .. } => {
                self.recover();
                self.tool_pairs.clear();
                let start = self.messages.len();
                if self.run_starts.last() != Some(&start) {
                    self.run_starts.push(start);
                }
            }
            Record::UserMessage { input } => {
                if self.run_starts.is_empty() || !self.pending.is_empty() {
                    return Err(invalid());
                }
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
            self.tool_pairs.push(self.messages.len() - 1);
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

    // Whole older runs first, then complete tool batches except the newest.
    // A user message or a text answer between batches must survive the trim.
    fn removable(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.run_starts
            .windows(2)
            .map(|w| w[0]..w[1])
            .chain(self.tool_pairs.windows(2).map(|w| w[0]..w[0] + 2))
    }

    pub fn trim(&self, budget: usize) -> Option<Record> {
        let mut ranges = self.removable().peekable();
        let first = ranges.peek()?.start;
        let sizes = self
            .messages
            .iter()
            .map(|m| serde_json::to_vec(m).unwrap().len() + 1)
            .collect::<Vec<_>>();
        let mut size = sizes.iter().sum::<usize>();
        let mut end = first;
        for range in ranges {
            if size <= budget || range.start != end {
                break;
            }
            end = range.end;
            size -= sizes[range].iter().sum::<usize>();
        }
        (end > first).then_some(Record::Trim {
            first,
            count: end - first,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn start() -> Record {
        Record::RunStart {
            mode: "plain".into(),
        }
    }
    fn user(s: &str) -> Record {
        Record::UserMessage { input: s.into() }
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
    fn result(id: &str) -> Record {
        Record::ToolResult {
            step: 1,
            id: id.into(),
            status: "ok".into(),
            duration_ms: 2,
            output: "done".into(),
            change: None,
            error_kind: None,
            read_path: None,
        }
    }
    #[test]
    fn replay_preserves_pairing_through_trim_and_interruption() {
        let mut c = Context::default();
        c.apply(&start()).unwrap();
        c.apply(&user("prior")).unwrap();
        c.apply(&start()).unwrap();
        c.apply(&user("current")).unwrap();
        c.apply(&response("a")).unwrap();
        assert!(c.recover());
        assert_eq!(c.messages[3]["content"][0]["is_error"], true);
        c.apply(&response("b")).unwrap();
        c.apply(&result("b")).unwrap();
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
    #[test]
    fn user_messages_cannot_split_a_tool_batch() {
        let mut c = Context::default();
        c.apply(&start()).unwrap();
        c.apply(&user("task")).unwrap();
        c.apply(&response("a")).unwrap();
        assert!(c.apply(&user("earlier")).is_err());
        c.apply(&result("a")).unwrap();
        c.apply(&user("look at b first")).unwrap();
        assert_eq!(c.messages.len(), 4);
        assert_eq!(c.messages[0]["content"], "task");
        assert_eq!(c.messages[1]["content"][0]["type"], "tool_use");
        assert_eq!(c.messages[2]["content"][0]["type"], "tool_result");
        assert_eq!(c.messages[3]["role"], "user");
        assert_eq!(c.messages[3]["content"], "look at b first");
    }

    #[test]
    fn trim_keeps_all_current_inputs_and_latest_results_through_replay() {
        let mut c = Context::default();
        let mut log = vec![
            start(),
            user("prior"),
            user("prior detail"),
            start(),
            user("task"),
        ];
        for id in ["a", "b", "c"] {
            log.push(response(id));
            log.push(result(id));
            log.push(user(id));
        }
        for event in &log {
            c.apply(event).unwrap();
        }
        assert!(c.apply(&Record::Trim { first: 0, count: 1 }).is_err());
        while let Some(trim) = c.trim(1) {
            c.apply(&trim).unwrap();
            log.push(trim);
        }
        assert_eq!(c.messages.len(), 6);
        assert_eq!(c.messages[0]["content"], "task");
        assert_eq!(c.messages[1]["content"], "a");
        assert_eq!(c.messages[2]["content"], "b");
        assert_eq!(c.messages[3]["content"][0]["id"], "c");
        assert_eq!(c.messages[4]["content"][0]["tool_use_id"], "c");
        assert_eq!(c.messages[5]["content"], "c");

        let mut restored = Context::default();
        for event in &log {
            restored.apply(event).unwrap();
        }
        assert_eq!(restored.messages, c.messages);
        restored.apply(&start()).unwrap();
        restored.apply(&user("next")).unwrap();
        let trim = restored.trim(1).unwrap();
        restored.apply(&trim).unwrap();
        assert_eq!(restored.messages, [json!({"role":"user","content":"next"})]);
    }
}
