//! One disclosure per user message. Follow-ups share the run's first group.
//! Only the last complete answer closes the run.
use super::model::{App, Call, CallResult, Group, Phase, Report, Row};
use super::theme::tr;
use crate::{app::Event, ui::Sev};
use jingwei::{Entry, Progress, Record, Status, Usage};
use serde_json::Value;
use std::{sync::Arc, time::Duration};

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
    first_group: Option<usize>,
    group: Option<usize>,
    files: Vec<File>,
    trimmed: bool,
    last_answer: Option<usize>,
    retries: u32,
}

fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", tr(if n == 1 { one } else { many }, "次修改"))
}
impl Summary {
    fn group_row(&mut self, rows: &mut Vec<Row>) -> usize {
        if let Some(index) = self.group {
            return index;
        }
        let index = rows.len();
        rows.push(Row::Group(Group {
            task: *self.first_group.get_or_insert(index),
            calls: vec![],
            live_from: None,
            intermediate: None,
        }));
        self.group = Some(index);
        index
    }
    fn change(&mut self, c: &Value) {
        let (Some(path), Some(after)) = (c["path"].as_str(), c["after"].as_str()) else {
            return;
        };
        let before = c["before"].as_str();
        if before == Some(after) {
            return;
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
    }
    fn files(&self, rows: &mut Vec<Row>, full: bool) {
        for f in &self.files {
            let (kind, note) = if !f.continuous {
                ("!", tr(" · external change", " · 外部修改"))
            } else if f.first.as_ref() == Some(&f.last) {
                ("↺", tr(" · restored", " · 已恢复原内容"))
            } else if f.first.is_none() {
                ("A", "")
            } else {
                ("M", "")
            };
            // Each tool summary already shows confirmed changes.
            if !full && note.is_empty() {
                continue;
            }
            rows.push(Row::File(
                kind.into(),
                f.path.clone(),
                format!("{}{note}", count(f.edits, "edit", "edits")),
            ));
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
    app.summary = Default::default();
    let Some(last) = history.last().map(|e| e.run_id) else {
        return;
    };
    let noun = if last == 1 { "task" } else { "tasks" };
    app.rows.push(Row::Summary(
        tr(
            &format!("Resumed · {last} previous {noun}"),
            &format!("已恢复会话 · {last} 个历史任务"),
        )
        .into(),
    ));
    let mut open = None;
    for e in history {
        if open.is_some_and(|id| id != e.run_id) {
            interrupted(app);
        }
        open = (!matches!(e.record, Record::RunEnd { .. })).then_some(e.run_id);
        record(app, Arc::new(e));
    }
    if open.is_some() {
        interrupted(app);
    }
}

pub fn interrupted(app: &mut App) {
    close_calls(app);
    app.summary.files(&mut app.rows, true);
    app.rows.push(Row::Note(
        Sev::Warn,
        tr(
            "Interrupted · incomplete execution log",
            "任务中断 · 执行记录不完整",
        )
        .into(),
    ));
    app.rows.push(Row::Report(Report {
        status: Status::Cancelled,
        duration: None,
    }));
}

// An incomplete log cannot tell us whether a requested write took place.
fn close_calls(app: &mut App) {
    let Some(start) = app.summary.first_group else {
        return;
    };
    let mut warnings = Vec::new();
    for (row, entry) in app.rows.iter_mut().enumerate().skip(start) {
        let Row::Group(group) = entry else {
            continue;
        };
        group.live_from = None;
        app.messages.invalidate(row);
        for call in &mut group.calls {
            if matches!(call.result, CallResult::Pending) {
                call.result = CallResult::Missing;
                app.messages.invalidate(row);
            }
            if call.status() == "unknown" && call.request()["name"] == "Edit" {
                let path = call.request()["input"]["path"].as_str().unwrap_or("?");
                warnings.push(Row::Note(
                    Sev::Warn,
                    format!("! {path} · {}", tr("Edit result unknown", "写入结果未确认")),
                ));
            }
        }
    }
    app.rows.extend(warnings);
}

fn finish_live(app: &mut App) {
    if let Some(row) = app.summary.group {
        if let Row::Group(g) = &mut app.rows[row] {
            if g.live_from.take().is_some() {
                app.messages.invalidate(row);
            }
        }
    }
}

pub fn receive(app: &mut App, event: Event) {
    match event {
        Event::Record(e) => {
            if matches!(
                e.record,
                Record::Response { .. }
                    | Record::ToolResult { .. }
                    | Record::UserMessage { .. }
                    | Record::RunEnd { .. }
                    | Record::Trim { .. }
            ) {
                app.messages.notify();
            }
            record(app, e)
        }
        Event::Progress(p) => {
            if matches!(p, Progress::Text(_))
                && app
                    .status
                    .task
                    .as_ref()
                    .is_some_and(|t| t.preview.is_empty())
            {
                finish_live(app);
            }
            let Some(task) = app.status.task.as_mut() else {
                return;
            };
            match p {
                Progress::Thinking => task.phase = Phase::Thinking,
                Progress::Text(t) => {
                    app.messages.notify();
                    task.phase = Phase::Responding;
                    task.preview.push_str(&t);
                }
                Progress::ToolStarted(id) => {
                    task.phase = Phase::Tool(id);
                }
                Progress::Retrying { attempt, limit } => {
                    task.phase = Phase::Retrying { attempt, limit }
                }
            }
        }
    }
}

fn record(app: &mut App, e: Arc<Entry>) {
    if matches!(
        e.record,
        Record::UserMessage { .. } | Record::Response { .. }
    ) {
        finish_live(app);
    }
    let index = app.trace.entries.len();
    app.trace.push(e.clone());
    if matches!(e.record, Record::RunEnd { .. }) {
        close_calls(app);
    }
    let s = &mut app.summary;
    match &e.record {
        Record::RunStart { .. } => *s = Summary::default(),
        Record::UserMessage { input } => {
            if let Some(t) = &mut app.status.task {
                t.queued.pop_front();
                t.preview.clear();
            }
            if let Some(answer) = s.last_answer.take() {
                let index = s.group_row(&mut app.rows);
                if let Row::Group(g) = &mut app.rows[index] {
                    g.intermediate = Some(app.trace.entries[answer].clone());
                    app.messages.invalidate(index);
                }
            }
            s.group = None;
            app.rows.push(Row::UserMessage(input.clone()));
        }
        Record::Request { attempt, .. } => {
            s.retries = *attempt;
            s.last_answer = None;
            if let Some(t) = &mut app.status.task {
                t.phase = Phase::Waiting;
                t.preview.clear()
            }
        }
        Record::Trim { .. } => {
            if !s.trimmed {
                app.rows.push(Row::Note(
                    Sev::Warn,
                    tr("Earlier context trimmed", "早期上下文已裁剪").into(),
                ))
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
            if stop_reason == "max_tokens" {
                if let Some(task) = &mut app.status.task {
                    task.preview.clear();
                }
                return;
            }
            let mut calls = Vec::new();
            for (block, value) in content.iter().enumerate() {
                if value["type"] != "tool_use" {
                    continue;
                }
                calls.push(Call {
                    response: e.clone(),
                    block,
                    result: CallResult::Pending,
                });
            }
            if calls.is_empty() {
                s.last_answer = Some(index);
                // Keep the live Markdown in place until RunEnd, or until a
                // queued user message makes this an intermediate answer.
                return;
            }
            if let Some(task) = &mut app.status.task {
                task.preview.clear();
            }
            let index = s.group_row(&mut app.rows);
            if let Row::Group(g) = &mut app.rows[index] {
                g.live_from = Some(g.calls.len());
                g.calls.extend(calls);
                app.messages.invalidate(index);
            }
        }
        Record::ToolResult {
            id,
            status,
            output,
            change,
            error_kind,
            ..
        } => {
            let Some(call) = app.trace.call(id) else {
                return;
            };
            let name = call["name"].as_str().unwrap_or_default();
            // Trace resolves the ID within this request. Match that exact
            // response block, even when a later turn reuses an ID.
            if let Some(row) = s.group {
                if let Row::Group(group) = &mut app.rows[row] {
                    if let Some(tool) = group
                        .calls
                        .iter_mut()
                        .rev()
                        .find(|tool| std::ptr::eq(tool.request(), call))
                    {
                        tool.result = CallResult::Recorded(e.clone());
                        app.messages.invalidate(row);
                    }
                }
            }
            if status == "ok" {
                if let ("Edit", Some(c)) = (name, change) {
                    s.change(c);
                }
            } else if error_kind.as_deref() == Some("boundary") {
                app.rows.push(Row::Note(
                    Sev::Warn,
                    format!(
                        "{} · {} · {output}",
                        tr("Blocked", "已拒绝"),
                        jingwei::trace::tool_label(call)
                    ),
                ));
            } else if status == "error" && error_kind.as_deref() != Some("unknown") {
                let target = call["input"]["path"]
                    .as_str()
                    .or_else(|| call["input"]["pattern"].as_str())
                    .unwrap_or("?");
                app.rows.push(Row::Note(
                    Sev::Err,
                    format!("{name} {} · {target} · {output}", tr("failed", "失败")),
                ));
            }
        }
        Record::RunEnd {
            status,
            duration_ms,
            error,
            ..
        } => {
            s.files(&mut app.rows, *status != Status::Completed);
            // A last-turn answer can be complete even if the budget runs out
            // before the pending follow-up. Keep that answer above the warning.
            if matches!(status, Status::Completed | Status::MaxTurns) {
                if let Some(i) = s.last_answer {
                    app.rows.push(Row::Assistant(app.trace.entries[i].clone()));
                }
            }
            if matches!(status, Status::Failed | Status::MaxTurns) {
                let mut reason = error
                    .as_deref()
                    .unwrap_or(tr("Execution failed", "执行失败"))
                    .to_owned();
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
            app.rows.push(Row::Report(Report {
                status: *status,
                duration: Some(Duration::from_millis(*duration_ms)),
            }));
            if let Some(task) = &mut app.status.task {
                task.recorded_end = true;
                task.preview.clear();
                task.phase = Phase::Finishing;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        update::{update, Action, Ev},
        view,
    };
    use super::*;
    use crate::ui::Msg;
    use crossterm::event::{
        KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    };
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
    fn into_history(mut a: App) -> Vec<Entry> {
        a.rows.clear(); // Release the transcript's references to the same log entries.
        a.trace
            .entries
            .into_iter()
            .map(|e| Arc::try_unwrap(e).unwrap())
            .collect()
    }
    fn rows(a: &App) -> String {
        view::flush_lines(a, 70, 0)
            .into_iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }
    fn pane(a: &App) -> String {
        view::frame(&mut a.clone(), 70, 24)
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
    fn navigate(a: &mut App, keys: &[KeyCode]) {
        view::frame(a, 70, 24);
        for &k in keys {
            key(a, k);
            view::frame(a, 70, 24);
        }
    }
    fn mouse(a: &mut App, kind: MouseEventKind, column: u16, row: u16) {
        update(
            a,
            Ev::Mouse(MouseEvent {
                kind,
                column,
                row,
                modifiers: KeyModifiers::NONE,
            }),
        );
    }
    fn position(a: &mut App, needle: &str) -> u16 {
        let frame = view::frame(a, 70, 24);
        frame
            .lines
            .iter()
            .position(|l| l.to_string().contains(needle))
            .unwrap_or_else(|| panic!("missing {needle:?} in {}", pane(a))) as u16
    }
    fn click(a: &mut App, needle: &str) {
        let row = position(a, needle);
        mouse(a, MouseEventKind::Down(MouseButton::Left), 5, row);
        mouse(a, MouseEventKind::Up(MouseButton::Left), 5, row);
    }
    fn lookup(a: &mut App, body: &str) {
        response(
            a,
            1,
            json!([
                {"type":"text","text":"Checking the source."},
                {"type":"tool_use","id":"x","name":"Read","input":{"path":"精卫.md"}}
            ]),
        );
        result(a, 1, "x", body, None);
    }

    #[test]
    fn completion_and_follow_up_preserve_open_calls_and_move_elapsed_time_with_the_answer() {
        let mut a = begin();
        update(&mut a, Ev::Paste("unfinished draft".into()));
        lookup(&mut a, "source line");
        click(&mut a, "▸ ✓ Read");
        let y = position(&mut a, "Output  source line");
        receive(
            &mut a,
            Event::Progress(Progress::Text("final answer\n".repeat(30))),
        );
        assert_eq!(position(&mut a, "Output  source line"), y);
        response(&mut a, 2, json!([{"type":"text","text":"final answer"}]));
        finish(&mut a, Status::Completed);
        update(&mut a, Ev::Msg(Msg::TaskEnd(None)));
        assert_eq!(position(&mut a, "Output  source line"), y);
        assert!(pane(&a).contains("New messages"));
        navigate(&mut a, &[KeyCode::End]);
        assert!(pane(&a).contains("• final answer\n\n◇ Worked for 4s"));
        assert!(pane(&a).contains("Output  source line"));
        assert_eq!(a.input.text, "unfinished draft");
        let before = position(&mut a, "Worked for");
        let submit = update(&mut a, Ev::Key(KeyCode::Enter.into()));
        assert_eq!(submit, Action::Submit("unfinished draft".into()));
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        step(&mut a, Record::RunStart { mode: "tui".into() });
        step(
            &mut a,
            Record::UserMessage {
                input: "unfinished draft".into(),
            },
        );
        let after = position(&mut a, "Worked for");
        assert!(after < before && after < position(&mut a, "unfinished draft"));
        let before_click = pane(&a);
        click(&mut a, "Worked for");
        assert_eq!(pane(&a), before_click);
        assert!(pane(&a).contains("Checking the source."));
    }

    #[test]
    fn elapsed_time_is_plain_text_and_tool_groups_are_visible_after_replay() {
        for with_tools in [false, true] {
            let mut a = begin();
            if with_tools {
                lookup(&mut a, "source line");
            }
            response(&mut a, 2, json!([{"type":"text","text":"answer"}]));
            step(
                &mut a,
                Record::RunEnd {
                    status: Status::Completed,
                    steps: if with_tools { 2 } else { 1 },
                    duration_ms: 19000,
                    error: None,
                },
            );
            let mut restored = App::new();
            restore(&mut restored, json!({}), into_history(a));
            for width in [40, 80, 120, 200] {
                let lines = view::flush_lines(&restored, width, 0);
                assert_eq!(lines.last().unwrap().to_string(), "◇ Worked for 19s");
            }
            let before = pane(&restored);
            assert_eq!(before.contains("▸ Read 精卫.md"), with_tools);
            assert!(!before.contains("source line"));
            click(&mut restored, "Worked for");
            assert_eq!(pane(&restored), before);
            assert!(!restored.messages.is_focused());
            if with_tools {
                click(&mut restored, "▸ Read 精卫.md");
                assert!(pane(&restored).contains("✓ Read"));
                navigate(&mut restored, &[KeyCode::Esc]);
                assert!(pane(&restored).contains("▸ Read 精卫.md"));
            }
        }
    }

    #[test]
    fn mouse_drill_down_and_copy_use_the_visible_columns_and_survive_a_session_switch() {
        let mut a = begin();
        lookup(&mut a, &format!("{}last\x1b[2J", "精卫\n".repeat(12)));
        response(&mut a, 2, json!([{"type":"text","text":"ready"}]));
        finish(&mut a, Status::Completed);
        update(&mut a, Ev::Msg(Msg::TaskEnd(None)));
        restore(&mut a, json!({}), Vec::new());
        assert!(a.trace.items.is_empty());
        click(&mut a, "▸ Read");
        assert!(!pane(&a).contains("Output"));
        let y = position(&mut a, "✓ Read");
        mouse(&mut a, MouseEventKind::Down(MouseButton::Left), 16, y);
        mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), 18, y);
        mouse(&mut a, MouseEventKind::Up(MouseButton::Left), 18, y);
        assert!(pane(&a).contains("Ctrl+Y Copy"));
        let copy = update(
            &mut a,
            Ev::Key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL)),
        );
        assert_eq!(copy, Action::Copy("精卫".into()));
        assert!(!pane(&a).contains("Output"));
        click(&mut a, "✓ Read");
        assert!(pane(&a).contains("Input  {") && pane(&a).contains("Output  精卫"));
        assert!(!rows(&a).contains("last"));
        click(&mut a, "Show all");
        assert!(rows(&a).contains("last") && !rows(&a).contains('\x1b'));
        mouse(&mut a, MouseEventKind::ScrollDown, 5, 8);
        click(&mut a, "Show less");
        assert!(!rows(&a).contains("last"));
    }

    #[test]
    fn streamed_answer_and_confirmed_answer_have_identical_styles_and_position() {
        let mut a = begin();
        lookup(&mut a, "evidence");
        step(
            &mut a,
            Record::Request {
                step: 2,
                attempt: 1,
                messages: 1,
                input_bytes: 1,
            },
        );
        let source = "## 结果\n**确认** `精卫.md`\n> 说明";
        receive(&mut a, Event::Progress(Progress::Text(source.into())));
        let live = view::frame(&mut a, 70, 24);
        let y = position(&mut a, "• 结果") as usize;
        assert!(live.lines[y + 1].to_string().starts_with("  确认"));
        step(
            &mut a,
            Record::Response {
                step: 2,
                attempt: 1,
                duration_ms: 20,
                usage: json!({}),
                content: vec![json!({"type":"text","text":source})],
                stop_reason: "end_turn".into(),
            },
        );
        assert_eq!(view::frame(&mut a, 70, 24).lines, live.lines);
        finish(&mut a, Status::Completed);
        let done = view::frame(&mut a, 70, 24);
        assert_eq!(done.lines[y..y + 3], live.lines[y..y + 3]);
        assert_eq!(done.lines[y + 4].to_string(), "◇ Worked for 4s");
        assert_eq!(done.lines[y + 5], ratatui::text::Line::default());
        assert_eq!(pane(&a).matches("• 结果").count(), 1);
    }
    #[test]
    fn captions_are_public_single_line_and_replay_with_their_calls() {
        let mut app = begin();
        response(
            &mut app,
            1,
            json!([
                {"type":"tool_use","id":"a","name":"Read","input":{"path":"a.rs","description":"检查边界\n\x1b[0m"}},
                {"type":"tool_use","id":"b","name":"Read","input":{"path":"a.rs"}}
            ]),
        );
        let live = rows(&app);
        assert!(live.contains("检查边界  [0m"));
        assert!(!live.contains('\x1b'));
        for id in ["a", "b"] {
            result(&mut app, 1, id, "contents", None);
        }
        finish(&mut app, Status::Completed);
        let mut replay = App::new();
        restore(&mut replay, json!({}), into_history(app));
        assert!(!rows(&replay).contains("检查边界"));
        assert_eq!(rows(&replay).matches("a.rs").count(), 1);
        update(&mut replay, Ev::Paste("draft".into()));
        for _ in 0..3 {
            navigate(&mut replay, &[KeyCode::Char('o')]);
            assert!(rows(&replay).contains("检查边界"));
            assert!(
                rows(&replay).contains("└  Read a.rs") && rows(&replay).contains("✓ Read a.rs")
            );
            navigate(&mut replay, &[KeyCode::Char('o')]);
            assert!(!rows(&replay).contains("检查边界"));
            assert_eq!(replay.input.text, "draft");
        }
    }

    #[test]
    fn editing_while_reading_history_does_not_follow_the_stream() {
        let mut app = begin();
        for i in 0..80 {
            app.rows.push(Row::Line(format!("line {i}")));
        }
        let first = |a: &mut App| view::frame(a, 80, 24).lines[0].to_string();
        first(&mut app);
        key(&mut app, KeyCode::PageUp);
        let anchor = first(&mut app);
        key(&mut app, KeyCode::Char('初'));
        update(&mut app, Ev::Paste("稿".into()));
        for _ in 0..100 {
            receive(&mut app, Event::Progress(Progress::Text("answer\n".into())));
            assert_eq!(first(&mut app), anchor);
        }
        assert_eq!(app.input.text, "初稿");
        assert!(pane(&app).contains("New messages"));
        key(&mut app, KeyCode::End);
        assert_ne!(first(&mut app), anchor);
        assert!(pane(&app).contains("answer"));
    }

    #[test]
    fn ctrl_o_in_a_long_old_answer_selects_that_task_and_restores_the_anchor() {
        let mut a = begin();
        lookup(&mut a, "first result");
        let long = (0..90)
            .map(|n| format!("paragraph {n}\n"))
            .collect::<String>();
        response(&mut a, 2, json!([{"type":"text","text":long}]));
        finish(&mut a, Status::Completed);
        update(&mut a, Ev::Msg(Msg::TaskEnd(None)));
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        step(&mut a, Record::RunStart { mode: "tui".into() });
        step(
            &mut a,
            Record::UserMessage {
                input: "later task".into(),
            },
        );
        response(
            &mut a,
            1,
            json!([{"type":"text","text":"different task"},{"type":"tool_use","id":"x","name":"Read","input":{"path":"other"}}]),
        );
        result(&mut a, 1, "x", "second result", None);
        finish(&mut a, Status::Completed);
        update(&mut a, Ev::Msg(Msg::TaskEnd(None)));
        navigate(&mut a, &[KeyCode::PageUp, KeyCode::PageUp]);
        let before = pane(&a);
        assert!(before.contains("paragraph") && !before.contains("Read"));
        navigate(&mut a, &[KeyCode::Char('o')]);
        assert!(pane(&a).contains("Checking the source."));
        assert!(!rows(&a).contains("different task"));
        navigate(&mut a, &[KeyCode::Char('o')]);
        assert_eq!(pane(&a), before);
    }

    #[test]
    fn hundred_reads_and_fifty_searches_leave_one_summary() {
        let mut a = begin();
        let calls=(0..150).map(|i|json!({"type":"tool_use","id":i.to_string(),"name":if i<100{"Read"}else{"Grep"},"input":{"path":format!("file{}",i%99)}})).collect();
        response(&mut a, 1, Value::Array(calls));
        for i in 0..150 {
            result(&mut a, 1, &i.to_string(), "source", None);
        }
        assert!(!rows(&a).contains("▸ Read 99 files"));
        assert_eq!(rows(&a).matches("✓ Read").count(), 100);
        response(&mut a, 2, json!([{"type":"text","text":"finished"}]));
        finish(&mut a, Status::Completed);
        let out = rows(&a);
        assert!(!out.contains("source"));
        assert!(out.contains("▸ Read 99 files, Searched 50 times"));
        assert!(out.ends_with("• finished\n\n◇ Worked for 4s"));
        assert_eq!(out.lines().filter(|s| !s.trim().is_empty()).count(), 4);
        click(&mut a, "▸ Read 99");
        assert_eq!(rows(&a).matches("✓").count(), 150);
        assert!(!rows(&a).contains("source"));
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
    fn only_current_process_is_visible_until_explicitly_expanded() {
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
            assert_eq!(pane(&a).matches(&message).count(), 1);
            assert_eq!(rows(&a).matches(&message).count(), 1);
            assert!(!pane(&a).contains("hidden"));
            result(&mut a, n, "same", "source", None);
        }
        assert!(!pane(&a).contains("comment 19!"));
        receive(
            &mut a,
            Event::Progress(Progress::Text("zero\none\ntwo\nthree\nfour\nfive".into())),
        );
        assert!(pane(&a).contains("• zero\n  one\n  two\n  three\n  four\n  five"));
        let streaming = view::pane(&a, 70, 24);
        assert_eq!(streaming.lines.len(), waiting.lines.len());
        assert!(!rows(&a).contains("five"));
        response(&mut a, 21, json!([{"type":"text","text":"final answer"}]));
        finish(&mut a, Status::Completed);
        assert!(!pane(&a).contains("comment 20!"));
        assert_eq!(rows(&a).matches("▸ Read main.rs").count(), 1);
        key(&mut a, KeyCode::Char('o'));
        let out = rows(&a);
        assert_eq!(out.matches("final answer").count(), 1);
        assert_eq!(out.matches("comment").count(), 20);
        assert_eq!(out.matches("✓ Read main.rs").count(), 20);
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
        key(&mut a, KeyCode::Char('o'));
        let out = rows(&a);
        assert!(out.contains("The dates differ."));
        assert!(out.contains("Checking both editions."));
        assert!(out.contains("Read draft.md"));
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
        assert!(live.contains("… Edit") && live.contains("✓ Grep") && live.contains("Read"));
        assert!(!live.contains("10000") && !rows(&a).contains("Edited"));
        result(
            &mut a,
            1,
            "e",
            "ok",
            Some(json!({"path":"src/undo.ts","line":11,"before":"a","after":"b"})),
        );
        assert!(pane(&a).contains("✓ Edit src/undo.ts"));
        response(&mut a, 2, json!([{"type":"text","text":"**Done**"}]));
        finish(&mut a, Status::Completed);
        assert!(rows(&a).contains("• Done\n\n◇ Worked for"));
        assert!(
            rows(&a).contains("Edited src/undo.ts")
                && rows(&a).contains("+1 −1")
                && !rows(&a).contains("5000")
        );
        use KeyCode::*;
        navigate(&mut a, &[PageUp, Up, Enter]);
        let calls = rows(&a);
        assert!(calls.contains("✓ Grep UNDO_MS in src/"));
        assert!(calls.contains("✓ Read src/undo.ts · 12"));
        assert!(!calls.contains("5000"));
        navigate(&mut a, &[Down, Down, Down, Enter]);
        let out = rows(&a);
        assert!(out.contains("12  − 5000\n        12  + 10000"), "{out}");
        assert!(!out.contains("− before") && !out.contains("source"));
        assert!(out.contains("Input  {") && out.contains("Output  ok"));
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
        assert!(
            out.contains("Created") && out.contains("new.md") && out.contains("+50 −0"),
            "{out}"
        );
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
        assert!(out.ends_with("Failed after 4s"));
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
        let out = rows(&a);
        assert!(
            out.contains("restored") && out.contains("external change") && out.contains("M  d")
        );
        assert_eq!(out.lines().count(), 3)
    }
    #[test]
    fn resume_replays_history_and_preserves_unconfirmed_edits() {
        let mut a = begin();
        response(&mut a, 1, json!([{"type":"text","text":"earlier answer"}]));
        finish(&mut a, Status::Completed);
        let mut history = into_history(a);
        let mut b = begin();
        response(
            &mut b,
            1,
            json!([{"type":"text","text":"past note"},{"type":"tool_use","id":"edit","name":"Edit","input":{"path":"work.rs"}}]),
        );
        let offset = history.len() as u64;
        history.extend(into_history(b).into_iter().map(|mut e| {
            e.run_id = 2;
            e.seq += offset;
            e
        }));
        let mut a = App::new();
        restore(&mut a, json!({}), history);
        let out = rows(&a);
        assert_eq!(
            out.lines().next().unwrap().trim(),
            "Resumed · 2 previous tasks"
        );
        assert!(out.contains("work.rs · Edit result unknown"));
        assert!(!out.contains("pending"));
        assert_eq!(out.matches("❯ review").count(), 2);
        assert!(out.contains("earlier answer"));
        assert!(!out.contains("past note"));
        key(&mut a, KeyCode::Char('o'));
        assert!(rows(&a).contains("past note"));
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
            let p = view::frame(&mut a, w, h);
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
        assert_eq!(rows(&app).matches("❯ look at y").count(), 2);
        assert!(!pane(&app).contains("⏳ queued"));
        assert!(!pane(&app).contains("earlier answer"));
        response(&mut app, 2, json!([{"type":"text","text":"final answer"}]));
        finish(&mut app, Status::Completed);
        update(&mut app, Ev::Msg(Msg::TaskEnd(None)));
        assert!(!rows(&app).contains("earlier answer"));
        assert!(rows(&app).contains("final answer"));
        key(&mut app, KeyCode::Char('o'));
        assert!(rows(&app).contains("earlier answer"));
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
