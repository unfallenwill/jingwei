//! Incremental projection of confirmed execution records. Stream previews never
//! enter terminal scrollback, which cannot be edited after a flush.
use super::model::{App, Edit, Exploration, Row};
use crate::{
    app::Event,
    ui::{elapsed_str, Sev},
};
use jingwei::{Entry, Progress, Record, Status, Usage};
use serde_json::Value;
use std::{collections::HashSet, sync::Arc, time::Duration};

#[derive(Clone, Debug)]
struct File {
    path: String,
    first: Option<String>,
    last: String,
    edits: usize,
    continuous: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub exploration: Exploration,
    reads: HashSet<String>,
    searches: usize,
    files: Vec<File>,
    trimmed: bool,
    last_answer: Option<usize>,
    pending_edits: Vec<(String, String)>,
    retries: u32,
}

fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}
fn block(rows: &mut Vec<Row>, row: Row) {
    if !matches!(rows.last(), None | Some(Row::Sep)) {
        rows.push(Row::Sep);
    }
    rows.push(row);
}

// An Edit replaces an exact fragment. Context lines in either end of the
// match identify the location, but are not part of the change.
fn edit_preview(change: &Value, input: &Value) -> Edit {
    let mut old = input["old"].as_str().unwrap_or_default();
    let mut new = input["new"].as_str().unwrap_or_default();
    let mut line = change["line"].as_u64();
    while let Some((head, rest)) = old.split_once('\n') {
        let Some(after) = new.strip_prefix(head).and_then(|s| s.strip_prefix('\n')) else {
            break;
        };
        old = rest;
        new = after;
        line = line.map(|n| n.saturating_add(1));
    }
    let suffix: usize = old
        .split_inclusive('\n')
        .rev()
        .zip(new.split_inclusive('\n').rev())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len())
        .sum();
    old = &old[..old.len() - suffix];
    new = &new[..new.len() - suffix];
    let removed = old.lines().count();
    let added = new.lines().count();
    Edit {
        path: change["path"].as_str().unwrap_or("?").into(),
        line,
        created: change["before"].is_null(),
        removed,
        added,
        excerpt: (removed + added <= 6
            && old.len() + new.len() <= 1024
            && old.lines().ne(new.lines()))
        .then(|| (old.into(), new.into())),
    }
}

impl Summary {
    fn finish_exploration(&mut self, rows: &mut Vec<Row>) {
        if !self.exploration.is_empty() {
            block(rows, Row::Explored(std::mem::take(&mut self.exploration)));
        }
    }

    fn change(&mut self, c: &Value) -> bool {
        let (Some(path), Some(after)) = (c["path"].as_str(), c["after"].as_str()) else {
            return false;
        };
        let before = c["before"].as_str();
        if before == Some(after) {
            return false;
        }
        if let Some(file) = self.files.iter_mut().find(|f| f.path == path) {
            file.continuous &= before == Some(file.last.as_str());
            file.last = after.into();
            file.edits += 1;
        } else {
            self.files.push(File {
                path: path.into(),
                first: before.map(String::from),
                last: after.into(),
                edits: 1,
                continuous: true,
            })
        }
        true
    }
    fn changed(&self) -> usize {
        self.files
            .iter()
            .filter(|f| f.continuous && f.first.as_ref() != Some(&f.last))
            .count()
    }
    pub fn stats(&self) -> String {
        let mut s = vec![];
        if !self.reads.is_empty() {
            s.push(format!("Read {}", count(self.reads.len(), "file", "files")))
        }
        if self.searches > 0 {
            s.push(count(self.searches, "search", "searches"))
        }
        let changed = self.changed();
        if changed > 0 {
            s.push(format!("{} changed", count(changed, "file", "files")))
        }
        s.join(" · ")
    }
    fn files(&self, rows: &mut Vec<Row>, full: bool) {
        for f in &self.files {
            let (kind, note) = if !f.continuous {
                ("!", " · external change")
            } else if f.first.as_ref() == Some(&f.last) {
                ("↺", " · restored")
            } else if f.first.is_none() {
                ("A", "")
            } else {
                ("M", "")
            };
            // Successful single edits already have an inline preview.
            if !full && f.edits == 1 && note.is_empty() {
                continue;
            }
            rows.push(Row::File(
                kind.into(),
                f.path.clone(),
                format!("{}{note}", count(f.edits, "edit", "edits")),
            ));
        }
        for (_, path) in &self.pending_edits {
            rows.push(Row::Note(
                Sev::Warn,
                format!("! {path} · Edit result unknown"),
            ))
        }
    }
}

pub fn clean(s: &str) -> String {
    crate::ui::clean_line(s)
}
fn public_text(content: &[Value]) -> impl Iterator<Item = &str> {
    content
        .iter()
        .filter(|block| block["type"] == "text")
        .filter_map(|block| block["text"].as_str())
}
pub fn text(e: &Entry) -> String {
    if let Record::Response { content, .. } = &e.record {
        public_text(content).collect::<Vec<_>>().join("\n")
    } else {
        String::new()
    }
}

pub fn restore(app: &mut App, header: Value, history: Vec<Entry>) {
    app.status = Default::default();
    app.trace = Default::default();
    app.trace.header = header;
    app.navigation = Default::default();
    app.summary = Default::default();
    let Some(last) = history.last().map(|e| e.run_id) else {
        return;
    };
    app.rows.push(Row::Summary(format!(
        "Resumed · {} previous tasks · Ctrl+O Trace",
        last
    )));
    for e in history {
        if e.run_id == last {
            record(app, Arc::new(e), true)
        } else {
            if let Record::Response { usage, .. } = &e.record {
                app.status.turn = Usage::from_value(usage);
                app.status.total.add(&app.status.turn)
            }
            app.trace.push(Arc::new(e))
        }
    }
    if !matches!(
        app.trace.entries.last().map(|e| &e.record),
        Some(Record::RunEnd { .. })
    ) {
        interrupted(app)
    }
}
pub fn interrupted(app: &mut App) {
    app.summary.finish_exploration(&mut app.rows);
    app.summary.files(&mut app.rows, true);
    app.rows.push(Row::Note(
        Sev::Warn,
        "Interrupted · incomplete execution log".into(),
    ));
}
pub fn receive(app: &mut App, event: Event) {
    match event {
        Event::Record(e) => record(app, e, false),
        Event::Progress(p) => {
            let Some(task) = app.status.task.as_mut() else {
                return;
            };
            match p {
                Progress::Thinking => task.phase = "Thinking".into(),
                Progress::Text(t) => {
                    task.phase = "Responding".into();
                    task.preview.push_str(&t);
                }
                Progress::ToolStarted(id) => {
                    if let Some(call) = app.trace.call(&id) {
                        let action = match call["name"].as_str() {
                            Some("Read") => "Reading",
                            Some("Edit") => "Editing",
                            Some("Glob") => "Finding",
                            Some("Grep") => "Searching",
                            _ => "Running",
                        };
                        let input = &call["input"];
                        let target = input["pattern"]
                            .as_str()
                            .or_else(|| input["path"].as_str())
                            .unwrap_or("?");
                        task.phase = format!("{action} {target}");
                    }
                }
                Progress::Retrying { attempt, limit } => {
                    task.phase = format!("Retrying request {attempt}/{limit}")
                }
            }
        }
    }
}

fn record(app: &mut App, e: Arc<Entry>, restoring: bool) {
    let index = app.trace.entries.len();
    app.trace.push(e.clone());
    let s = &mut app.summary;
    match &e.record {
        Record::RunStart { .. } => *s = Summary::default(),
        Record::UserMessage { input } => {
            if let Some(t) = &mut app.status.task {
                t.queued.pop_front();
            }
            s.finish_exploration(&mut app.rows);
            block(
                &mut app.rows,
                Row::UserMessage(if restoring {
                    crate::ui::truncate_cols(input.lines().next().unwrap_or(""), 80)
                } else {
                    input.clone()
                }),
            )
        }
        Record::Request { attempt, .. } => {
            s.retries = *attempt;
            s.last_answer = None;
            if let Some(t) = &mut app.status.task {
                t.phase = "Waiting for model".into();
                t.preview.clear()
            }
        }
        Record::Trim { .. } => {
            s.finish_exploration(&mut app.rows);
            if !s.trimmed {
                app.rows
                    .push(Row::Note(Sev::Warn, "Earlier context trimmed".into()))
            }
            s.trimmed = true;
        }
        Record::RequestError { .. } => {
            if let Some(t) = &mut app.status.task {
                t.preview.clear()
            }
        }
        Record::Response {
            content,
            usage,
            stop_reason,
            ..
        } => {
            app.status.turn = Usage::from_value(usage);
            app.status.total.add(&app.status.turn);
            let mut tools = false;
            for call in content.iter().filter(|b| b["type"] == "tool_use") {
                tools = true;
                if call["name"] == "Edit" && stop_reason != "max_tokens" {
                    s.pending_edits.push((
                        call["id"].as_str().unwrap_or_default().into(),
                        call["input"]["path"].as_str().unwrap_or("?").into(),
                    ))
                }
            }
            if let Some(t) = &mut app.status.task {
                t.preview.clear();
            }
            if !restoring && stop_reason != "max_tokens" {
                if !tools {
                    s.last_answer = Some(index);
                } else if public_text(content).any(|text| !text.trim().is_empty()) {
                    s.finish_exploration(&mut app.rows);
                    block(&mut app.rows, Row::Assistant(e));
                }
            }
        }
        Record::ToolResult {
            id,
            status,
            output,
            change,
            read_path,
            error_kind,
            ..
        } => {
            let Some(call) = app.trace.call(id) else {
                return;
            };
            let name = call["name"].as_str().unwrap_or_default();
            if error_kind.as_deref() != Some("unknown") {
                s.pending_edits.retain(|(k, _)| k != id)
            }
            if name == "Edit" || status != "ok" {
                s.finish_exploration(&mut app.rows);
            }
            if status == "ok" {
                match name {
                    "Read" => {
                        if let Some(path) = read_path
                            .as_deref()
                            .or_else(|| call["input"]["path"].as_str())
                        {
                            s.reads.insert(path.into());
                            if !restoring {
                                let input = &call["input"];
                                let target = input["around"]
                                    .as_u64()
                                    .or_else(|| input["offset"].as_u64());
                                s.exploration.reads.push(match target {
                                    Some(line) => format!("{path} · {line}"),
                                    None => path.into(),
                                });
                            }
                        }
                    }
                    "Glob" | "Grep" => {
                        s.searches += 1;
                        if !restoring {
                            let pattern = call["input"]["pattern"].as_str().unwrap_or("?");
                            let path = call["input"]["path"].as_str().unwrap_or(".");
                            s.exploration.searches.push(format!("{pattern} in {path}"));
                        }
                    }
                    "Edit" => {
                        if let Some(c) = change {
                            if s.change(c) && !restoring {
                                block(&mut app.rows, Row::Edited(edit_preview(c, &call["input"])));
                            }
                        }
                    }
                    _ => (),
                }
            } else if error_kind.as_deref() == Some("boundary") {
                app.rows.push(Row::Note(
                    Sev::Warn,
                    format!("Blocked · {} · {output}", jingwei::trace::tool_label(call)),
                ));
            } else if !restoring
                && name == "Edit"
                && status == "error"
                && error_kind.as_deref() != Some("unknown")
            {
                block(
                    &mut app.rows,
                    Row::Note(
                        Sev::Err,
                        format!(
                            "Edit failed · {} · {output}",
                            call["input"]["path"].as_str().unwrap_or("?")
                        ),
                    ),
                );
            }
        }
        Record::RunEnd {
            status,
            duration_ms,
            error,
            ..
        } => {
            s.finish_exploration(&mut app.rows);
            s.files(&mut app.rows, restoring || *status != Status::Completed);
            // A last-turn answer can be complete even if the budget runs out
            // before the pending follow-up. Keep that answer above the warning.
            if !restoring && matches!(status, Status::Completed | Status::MaxTurns) {
                if let Some(i) = s.last_answer {
                    block(&mut app.rows, Row::Assistant(app.trace.entries[i].clone()));
                }
            }
            if matches!(status, Status::Failed | Status::MaxTurns) {
                let mut reason = error.as_deref().unwrap_or("Execution failed").to_owned();
                if s.retries > 1
                    && matches!(
                        app.trace
                            .entries
                            .get(index.saturating_sub(1))
                            .map(|e| &e.record),
                        Some(Record::RequestError { .. })
                    )
                {
                    reason.push_str(&format!(" · {} attempts", s.retries))
                }
                app.rows.push(Row::Note(Sev::Err, reason))
            }
            let mut parts = vec![];
            let stats = s.stats();
            if !stats.is_empty() {
                parts.push(stats);
            }
            match status {
                Status::Completed if restoring => parts.push("Completed".into()),
                Status::Completed => (),
                Status::Cancelled => parts.push("Interrupted".into()),
                Status::Failed => parts.push("Failed".into()),
                Status::MaxTurns => parts.push("Max turns".into()),
            }
            parts.push(elapsed_str(Duration::from_millis(*duration_ms)));
            block(&mut app.rows, Row::Summary(parts.join(" · ")));
            if let Some(task) = &mut app.status.task {
                task.recorded_end = true;
                task.preview.clear();
                task.phase = "Finishing".into();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        model::Mode,
        trace,
        update::{update, Ev},
        view,
    };
    use super::*;
    use crate::ui::Msg;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use serde_json::json;

    fn step(app: &mut App, r: Record) {
        let seq = app.trace.entries.len() as u64 + 2;
        receive(
            app,
            Event::Record(Arc::new(Entry {
                seq,
                time_ms: seq * 10,
                run_id: 1,
                record: r,
            })),
        )
    }
    fn begin() -> App {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        step(&mut a, Record::RunStart { mode: "tui".into() });
        step(
            &mut a,
            Record::UserMessage {
                input: "review".into(),
            },
        );
        a
    }
    fn response(a: &mut App, step_no: u32, content: Value) {
        step(
            a,
            Record::Request {
                step: step_no,
                attempt: 1,
                messages: 1,
                input_bytes: 42,
            },
        );
        step(
            a,
            Record::Response {
                step: step_no,
                attempt: 1,
                duration_ms: 43,
                usage: json!({"input_tokens":10,"output_tokens":2}),
                content: content.as_array().unwrap().clone(),
                stop_reason: "end_turn".into(),
            },
        );
    }
    fn result(a: &mut App, n: u32, id: &str, output: &str, change: Option<Value>) {
        step(
            a,
            Record::ToolResult {
                step: n,
                id: id.into(),
                status: "ok".into(),
                duration_ms: 2,
                output: output.into(),
                change,
                error_kind: None,
                read_path: None,
            },
        );
    }
    fn finish(a: &mut App, status: Status) {
        step(
            a,
            Record::RunEnd {
                status,
                steps: 1,
                duration_ms: 4100,
                error: (status == Status::Failed).then(|| "broken".into()),
            },
        );
    }
    fn rows(a: &App) -> String {
        view::flush_lines(a, 70, 0)
            .into_iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }
    fn pane(a: &App) -> String {
        view::pane(a, 70, 24)
            .lines
            .into_iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }
    fn key(a: &mut App, k: KeyCode) {
        let mods = if k == KeyCode::Char('o') {
            KeyModifiers::CONTROL
        } else {
            KeyModifiers::NONE
        };
        update(a, Ev::Key(KeyEvent::new(k, mods)));
    }
    #[test]
    fn hundred_reads_and_fifty_searches_leave_one_summary() {
        let mut a = begin();
        let calls=(0..150).map(|i|json!({"type":"tool_use","id":i.to_string(),"name":if i<100{"Read"}else{"Grep"},"input":{"path":format!("file{}",i%99)}})).collect();
        response(&mut a, 1, Value::Array(calls));
        for i in 0..150 {
            result(&mut a, 1, &i.to_string(), "source", None);
        }
        assert_eq!(rows(&a).trim(), "review");
        assert!(pane(&a).contains("Read 99 files · 50 searches"));
        assert_eq!(pane(&a).matches("Explored").count(), 1);
        response(&mut a, 2, json!([{"type":"text","text":"finished"}]));
        finish(&mut a, Status::Completed);
        let out = rows(&a);
        assert_eq!(out.matches("Explored").count(), 1);
        assert!(out.contains("Read file0, file1 (+98)"));
        assert!(!out.contains("source") && !pane(&a).contains("Explored"));
        assert!(out.contains("• finished\n\n  Read 99 files · 50 searches · 4s"));
        assert_eq!(out.lines().filter(|s| !s.trim().is_empty()).count(), 6);
        assert_eq!(a.status.total.input, 20);
        assert_eq!(
            a.trace
                .items
                .iter()
                .filter(|i| i.block.is_some() && i.end.is_some())
                .count(),
            150
        );
    }
    #[test]
    fn confirmed_notes_leave_the_preview_and_stay_in_scrollback_once() {
        let mut a = begin();
        receive(&mut a, Event::Progress(Progress::Thinking));
        update(&mut a, Ev::Tick(Duration::from_secs(60)));
        assert!(pane(&a).contains("Thinking"));
        let waiting = view::pane(&a, 70, 24);
        assert!(waiting.lines.len() <= 6);
        for n in 1..=20 {
            let message = format!("comment {n}!");
            receive(&mut a, Event::Progress(Progress::Text(message.clone())));
            assert!(pane(&a).contains(&message));
            assert!(!rows(&a).contains(&message));
            response(
                &mut a,
                n,
                json!([{"type":"thinking","thinking":"hidden"},{"type":"text","text":message},{"type":"tool_use","id":"same","name":"Read","input":{"path":"main.rs"}}]),
            );
            receive(
                &mut a,
                Event::Progress(Progress::ToolStarted("same".into())),
            );
            assert!(pane(&a).contains("Reading main.rs"));
            assert!(!pane(&a).contains(&message));
            assert_eq!(rows(&a).matches(&message).count(), 1);
            assert!(!pane(&a).contains("hidden"));
            result(&mut a, n, "same", "source", None);
        }
        assert!(!pane(&a).contains("comment 19!"));
        receive(
            &mut a,
            Event::Progress(Progress::Text("zero\none\ntwo\nthree\nfour\nfive".into())),
        );
        assert!(!pane(&a).contains("zero"));
        assert!(pane(&a).contains("five"));
        assert!(pane(&a).contains("… two\n  three\n  four\n  five"));
        let streaming = view::pane(&a, 70, 24);
        assert_eq!(
            streaming.lines.len() - waiting.lines.len(),
            7,
            "one read, four preview lines and two gaps"
        );
        assert!(!rows(&a).contains("five"));
        response(&mut a, 21, json!([{"type":"text","text":"final answer"}]));
        finish(&mut a, Status::Completed);
        let out = rows(&a);
        assert_eq!(out.matches("final answer").count(), 1);
        assert_eq!(out.matches("comment").count(), 20);
        let last = out.find("comment 20!").unwrap();
        assert!(out.find("comment 1!").unwrap() < last);
        assert!(last < out.find("final answer").unwrap());
        assert!(!out.contains("hidden") && !out.contains("source"));
        assert!(!pane(&a).contains("five"));
    }
    #[test]
    fn only_completed_public_text_survives_retries_and_truncation() {
        let mut a = begin();
        receive(
            &mut a,
            Event::Progress(Progress::Text("discarded preview".into())),
        );
        step(
            &mut a,
            Record::RequestError {
                step: 1,
                attempt: 1,
                duration_ms: 5,
                error: "retry".into(),
            },
        );
        assert!(!pane(&a).contains("discarded preview"));
        response(
            &mut a,
            1,
            json!([
                {"type":"thinking","thinking":"private","text":"metadata"},
                {"type":"text","text":"The dates differ."},
                {"type":"text","text":"Checking both editions."},
                {"type":"tool_use","id":"r","name":"Read","input":{"path":"draft.md"}}
            ]),
        );
        result(&mut a, 1, "r", "source", None);
        for width in [3, 12, 23] {
            let lines = view::flush_lines(&a, width, 1);
            assert!(!lines.is_empty());
            assert!(lines.iter().all(|line| line.width() <= width));
        }
        step(
            &mut a,
            Record::Response {
                step: 2,
                attempt: 1,
                duration_ms: 1,
                usage: json!({}),
                content: vec![
                    json!({"type":"text","text":"unfinished"}),
                    json!({"type":"tool_use","id":"more","name":"Read","input":{}}),
                ],
                stop_reason: "max_tokens".into(),
            },
        );
        finish(&mut a, Status::Failed);
        let out = rows(&a);
        assert!(out.contains("The dates differ."));
        assert!(out.contains("Checking both editions."));
        assert!(out.contains("• Read draft.md"));
        for skipped in [
            "discarded preview",
            "private",
            "metadata",
            "source",
            "unfinished",
        ] {
            assert!(!out.contains(skipped), "{out}");
        }
    }
    #[test]
    fn trace_details_are_lazy_safe_and_do_not_move_with_new_records() {
        let mut a = begin();
        response(
            &mut a,
            1,
            json!([{"type":"tool_use","id":"r","name":"Read","input":{"path":"file"}}]),
        );
        result(
            &mut a,
            1,
            "r",
            &format!("{}last\x1b[2J", "hello\n".repeat(8000)),
            None,
        );
        a.input.text = "draft".into();
        for _ in 0..100 {
            key(&mut a, KeyCode::Char('o'));
            assert_eq!(a.mode, Mode::Trace);
            let lines = trace::render(&mut a, 60, 9);
            assert!(lines.iter().any(|l| l.to_string().contains("Read file")));
            assert!(!lines.iter().any(|l| l.to_string().contains("hello")));
            key(&mut a, KeyCode::Char('o'));
        }
        assert_eq!(rows(&a).trim(), "review");
        assert_eq!(a.input.text, "draft");
        key(&mut a, KeyCode::Char('o'));
        key(&mut a, KeyCode::Enter);
        trace::render(&mut a, 60, 9);
        key(&mut a, KeyCode::End);
        response(&mut a, 2, json!([{"type":"text","text":"done"}]));
        finish(&mut a, Status::Completed);
        assert_eq!(a.mode, Mode::Trace);
        let lines = trace::render(&mut a, 60, 9);
        assert!(lines.iter().any(|l| l.to_string().contains("last")));
        assert!(!lines.iter().any(|l| l.to_string().contains('\x1b')));
        key(&mut a, KeyCode::Esc);
        assert!(trace::render(&mut a, 60, 9)
            .iter()
            .any(|l| l.to_string().starts_with('▸') && l.to_string().contains("Read file")));
        key(&mut a, KeyCode::Esc);
        assert_eq!(a.mode, Mode::Conversation);
        assert_eq!(rows(&a).matches("done").count(), 1);
    }
    #[test]
    fn a_confirmed_edit_shows_only_changed_lines_between_lookup_and_answer() {
        let mut a = begin();
        response(
            &mut a,
            1,
            json!([
                {"type":"tool_use","id":"s","name":"Grep","input":{"pattern":"UNDO_MS","path":"src/"}},
                {"type":"tool_use","id":"r","name":"Read","input":{"path":"src/undo.ts","around":12}},
                {"type":"tool_use","id":"e","name":"Edit","input":{"path":"src/undo.ts","old":"before\n5000\nafter","new":"before\n10000\nafter"}}
            ]),
        );
        result(&mut a, 1, "s", "source", None);
        result(&mut a, 1, "r", "source", None);
        let live = pane(&a);
        assert!(live.contains("• Explored\n  └ Search UNDO_MS in src/\n    Read src/undo.ts · 12"));
        assert!(!live.contains("10000") && !rows(&a).contains("Edited"));
        result(
            &mut a,
            1,
            "e",
            "ok",
            Some(json!({"path":"src/undo.ts","line":11,"before":"a","after":"b"})),
        );
        assert!(!pane(&a).contains("Explored"));
        response(&mut a, 2, json!([{"type":"text","text":"**Done**"}]));
        finish(&mut a, Status::Completed);
        let out = rows(&a);
        assert!(
            out.contains("• Edited src/undo.ts  +1 −1\n  12  − 5000\n  12  + 10000\n\n• Done"),
            "{out}"
        );
        assert_eq!(out.matches("Explored").count(), 1);
        assert_eq!(out.matches("src/undo.ts").count(), 2);
        assert!(!out.contains("before") && !out.contains("source"));
        for w in [2, 3, 5, 12, 20, 32] {
            assert!(
                view::flush_lines(&a, w, 0)
                    .iter()
                    .all(|line| line.width() <= w),
                "width {w}"
            );
        }
    }

    #[test]
    fn failed_unchanged_and_large_edits_do_not_print_the_requested_content() {
        let mut a = begin();
        let input = json!({"path":"draft.md","old":"x","new":"proposed"});
        response(
            &mut a,
            1,
            json!([
                {"type":"tool_use","id":"fail","name":"Edit","input":input},
                {"type":"tool_use","id":"same","name":"Edit","input":input},
                {"type":"tool_use","id":"create","name":"Edit","input":{"path":"new.md","old":"","new":"private\n".repeat(50)}}
            ]),
        );
        step(
            &mut a,
            Record::ToolResult {
                step: 1,
                id: "fail".into(),
                status: "error".into(),
                duration_ms: 1,
                output: "File changed since Read".into(),
                change: None,
                error_kind: None,
                read_path: None,
            },
        );
        result(&mut a, 1, "same", "No change", None);
        result(
            &mut a,
            1,
            "create",
            "ok",
            Some(json!({"path":"new.md","before":null,"after":"b","line":1})),
        );
        finish(&mut a, Status::Completed);
        let out = rows(&a);
        assert!(out.contains("Edit failed") && out.contains("File changed since Read"));
        assert!(out.contains("• Created new.md  +50 −0"));
        assert!(!out.contains("proposed") && !out.contains("private") && !out.contains("Edited"));
    }

    #[test]
    fn edits_are_grouped_by_path_even_on_failure() {
        let mut a = begin();
        for n in 1..=10 {
            response(
                &mut a,
                n,
                json!([{"type":"tool_use","id":"e","name":"Edit","input":{"path":"a","old":"x","new":"y"}}]),
            );
            result(
                &mut a,
                n,
                "e",
                "ok",
                Some(
                    json!({"path":"a","before":(n>1).then(||(n-1).to_string()),"after":n.to_string()}),
                ),
            );
        }
        finish(&mut a, Status::Failed);
        update(&mut a, Ev::Msg(Msg::TaskEnd(Some("broken".into()))));
        let out = rows(&a);
        assert_eq!(out.matches("A  a").count(), 1);
        assert!(out.contains("10 edits"));
        assert_eq!(out.matches("broken").count(), 1);
        assert!(out.contains("1 file changed · Failed"));
    }
    #[test]
    fn noops_reversals_and_discontinuous_edits_are_distinct() {
        let mut s = Summary::default();
        for (path, before, after) in [
            ("a", "1", "1"),
            ("b", "1", "2"),
            ("b", "2", "1"),
            ("c", "1", "2"),
            ("c", "3", "4"),
            ("d", "1", "2"),
        ] {
            s.change(&json!({"path":path,"before":before,"after":after}));
        }
        let mut a = App::new();
        s.files(&mut a.rows, true);
        assert_eq!(s.changed(), 1);
        let out = rows(&a);
        assert!(
            out.contains("restored") && out.contains("external change") && out.contains("M  d")
        );
        assert_eq!(out.lines().count(), 3)
    }
    #[test]
    fn resume_replays_only_latest_summary_and_preserves_unconfirmed_edits() {
        let mut a = begin();
        response(&mut a, 1, json!([{"type":"text","text":"earlier answer"}]));
        finish(&mut a, Status::Completed);
        a.rows.clear(); // Release the transcript’s shared answer record before exporting the log.
        let mut history = a
            .trace
            .entries
            .into_iter()
            .map(|e| Arc::try_unwrap(e).unwrap())
            .collect::<Vec<_>>();
        let mut b = begin();
        response(
            &mut b,
            1,
            json!([{"type":"text","text":"past note"},{"type":"tool_use","id":"edit","name":"Edit","input":{"path":"work.rs"}}]),
        );
        b.rows.clear();
        let offset = history.len() as u64;
        history.extend(b.trace.entries.into_iter().map(|e| {
            let mut e = Arc::try_unwrap(e).unwrap();
            e.run_id = 2;
            e.seq += offset;
            e
        }));
        let mut a = App::new();
        restore(&mut a, json!({}), history);
        assert!(rows(&a).contains("work.rs · Edit result unknown"));
        assert_eq!(rows(&a).matches("  review").count(), 1);
        assert!(!rows(&a).contains("earlier answer"));
        assert!(!rows(&a).contains("past note"));
        assert!(trace::render(&mut a, 80, 24)
            .iter()
            .any(|l| l.to_string().contains("earlier answer")));
        assert_eq!(a.status.total.input, 20);
    }

    #[test]
    fn cancelled_run_keeps_edits_and_drops_truncated_answer() {
        let mut a = begin();
        response(
            &mut a,
            1,
            json!([{"type":"tool_use","id":"e","name":"Edit","input":{"path":"one.rs"}}]),
        );
        result(
            &mut a,
            1,
            "e",
            "ok",
            Some(json!({"path":"one.rs","before":"a","after":"b"})),
        );
        receive(&mut a, Event::Progress(Progress::Text("unstable".into())));
        a.cancel_sent = true;
        assert!(pane(&a).contains("Cancelling"));
        finish(&mut a, Status::Cancelled);
        assert!(rows(&a).contains("M  one.rs"));
        assert!(rows(&a).contains("Interrupted"));
        assert!(!rows(&a).contains("unstable"));
        assert!(!pane(&a).contains("unstable"));
    }
    #[test]
    fn boundary_warning_and_trim_are_visible_but_retries_do_not_scroll() {
        let mut a = begin();
        for _ in 0..2 {
            step(&mut a, Record::Trim { first: 0, count: 1 })
        }
        response(
            &mut a,
            1,
            json!([{"type":"tool_use","id":"r","name":"Read","input":{"path":"../private"}}]),
        );
        step(
            &mut a,
            Record::ToolResult {
                step: 1,
                id: "r".into(),
                status: "error".into(),
                duration_ms: 1,
                output: "denied".into(),
                change: None,
                error_kind: Some("boundary".into()),
                read_path: None,
            },
        );
        assert_eq!(rows(&a).matches("trimmed").count(), 1);
        assert!(rows(&a).contains("Blocked · Read ../private"));
        receive(
            &mut a,
            Event::Progress(Progress::Retrying {
                attempt: 2,
                limit: 3,
            }),
        );
        assert!(pane(&a).contains("Retrying request 2/3"));
        response(&mut a, 2, json!([{"type":"text","text":"ok"}]));
        finish(&mut a, Status::Completed);
        assert!(!rows(&a).contains("Retrying"));
        assert!(!pane(&a).contains("Retrying"));
    }
    #[test]
    fn small_terminal_and_untrusted_output_stay_within_bounds() {
        let mut a = begin();
        receive(
            &mut a,
            Event::Progress(Progress::Text("精卫\x1b[2J👩‍💻".repeat(300))),
        );
        for (w, h) in [(12, 5), (20, 7), (40, 10)] {
            let p = view::pane(&a, w, h);
            assert!(p.lines.len() <= h as usize);
            assert!(p
                .lines
                .iter()
                .all(|l| l.width() <= w as usize && !l.to_string().contains('\x1b')));
            assert!(p.lines.iter().any(|l| l.to_string().contains("0s")));
        }
    }

    #[test]
    fn input_stays_live_while_working_and_balances_the_switch() {
        let mut app = begin();
        response(&mut app, 1, json!([{"type":"text","text":"**kept**"}]));
        finish(&mut app, Status::Completed);
        assert!(app.working(), "the worker has not exited yet");
        update(&mut app, Ev::Paste("draft".into()));
        assert_eq!(app.input.text, "draft", "the editor stays live");
        update(&mut app, Ev::Msg(Msg::TaskEnd(None)));
        assert!(!app.working());
        assert!(!rows(&app).contains("Interrupted"));
        restore(&mut app, json!({}), vec![]);
        assert!(app.trace.entries.is_empty());
        assert!(rows(&app).contains("kept"));
    }

    #[test]
    fn user_messages_acknowledge_one_preview_each_and_only_final_answer_flushes() {
        let mut app = begin();
        let queue = &mut app.status.task.as_mut().unwrap().queued;
        queue.extend(["look at y".to_string(), "look at y".to_string()]);
        assert!(pane(&app).contains("⏳ queued · look at y (+1)"));
        response(
            &mut app,
            1,
            json!([{"type":"text","text":"earlier answer"}]),
        );
        let input = Record::UserMessage {
            input: "look at y".into(),
        };
        step(&mut app, input.clone());
        assert_eq!(app.status.task.as_ref().unwrap().queued.len(), 1);
        step(&mut app, input);
        assert!(app.status.task.as_ref().unwrap().queued.is_empty());
        assert_eq!(rows(&app).matches("  look at y").count(), 2);
        assert!(!pane(&app).contains("⏳ queued"));
        assert!(!pane(&app).contains("earlier answer"));
        response(&mut app, 2, json!([{"type":"text","text":"final answer"}]));
        finish(&mut app, Status::Completed);
        update(&mut app, Ev::Msg(Msg::TaskEnd(None)));
        assert!(!rows(&app).contains("earlier answer"));
        assert!(rows(&app).contains("final answer"));
        let timeline = trace::render(&mut app, 80, 24)
            .into_iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(timeline.contains("earlier answer"));
        assert!(timeline.contains("User  review"));
        assert_eq!(timeline.matches("User  look at y").count(), 2);
    }

    #[test]
    fn unprocessed_messages_warn_without_overwriting_the_draft() {
        let mut app = begin();
        app.status
            .task
            .as_mut()
            .unwrap()
            .queued
            .push_back("too late".into());
        update(&mut app, Ev::Paste("draft".into()));
        finish(&mut app, Status::Cancelled);
        update(&mut app, Ev::Msg(Msg::TaskEnd(None)));
        assert!(rows(&app).contains("Undelivered messages: 1"));
        assert_eq!(app.input.text, "draft");
    }

    #[test]
    fn turn_limit_keeps_the_last_complete_answer_alongside_the_warning() {
        let mut app = begin();
        app.status
            .task
            .as_mut()
            .unwrap()
            .queued
            .push_back("follow-up".into());
        response(
            &mut app,
            1,
            json!([{"type":"text","text":"initial answer"}]),
        );
        finish(&mut app, Status::MaxTurns);
        update(&mut app, Ev::Msg(Msg::TaskEnd(None)));
        let text = rows(&app);
        assert!(text.contains("initial answer"));
        assert!(text.contains("Undelivered messages: 1"));
        assert!(!text.contains("  follow-up"));
    }
}
