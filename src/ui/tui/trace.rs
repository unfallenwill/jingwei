//! Full-screen view of the current session. Selection is an absolute item
//! index so reading an older operation survives new records arriving.
use super::{
    conversation::clean,
    model::App,
    theme::{SELECTED, THEME},
};
use crate::ui::{truncate_cols, wrap_cols};
use crossterm::event::KeyCode;
use jingwei::{
    trace::{Item, Trace},
    Record,
};
use ratatui::text::{Line, Span};
use serde_json::Value;

#[derive(Default, Debug, Clone)]
pub struct Navigation {
    selected: Option<usize>,
    top: usize,
    page: usize,
    pub detail: Option<Detail>,
}
#[derive(Default, Debug, Clone)]
pub struct Detail {
    item: usize,
    offset: usize,
    layout: Option<DetailLayout>,
}
#[derive(Debug, Clone)]
struct DetailLayout {
    width: usize,
    end: Option<usize>,
    rows: Vec<(usize, String)>,
}
impl DetailLayout {
    fn new(text: &str, width: usize, end: Option<usize>) -> Self {
        let mut pos = 0;
        let mut rows = Vec::new();
        for line in text.split('\n') {
            for chunk in wrap_cols(line, width) {
                let start = pos;
                pos += chunk.len();
                rows.push((start, chunk));
            }
            pos += 1;
        }
        Self { width, end, rows }
    }
    fn row_at(&self, pos: usize) -> usize {
        self.rows
            .partition_point(|(start, _)| *start <= pos)
            .saturating_sub(1)
    }
}

impl Navigation {
    fn cursor(&self, len: usize) -> usize {
        self.selected.unwrap_or_else(|| len.saturating_sub(1))
    }
    pub fn key(&mut self, key: KeyCode, len: usize) {
        if len == 0 {
            return;
        }
        let page = self.page.max(1);
        let current = self.cursor(len);
        if key == KeyCode::Enter && self.detail.is_none() {
            self.selected = Some(current);
            self.detail = Some(Detail {
                item: current,
                ..Default::default()
            });
            return;
        }
        let (i, last) = match &self.detail {
            Some(d) => (
                d.offset,
                d.layout
                    .as_ref()
                    .map_or(0, |layout| layout.rows.len().saturating_sub(page)),
            ),
            None => (current, len - 1),
        };
        let next = match key {
            KeyCode::Up | KeyCode::Char('k') => i.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => i.saturating_add(1),
            KeyCode::PageUp => i.saturating_sub(page),
            KeyCode::PageDown => i.saturating_add(page),
            KeyCode::Home | KeyCode::Char('g') => 0,
            KeyCode::End | KeyCode::Char('G') => last,
            _ => return,
        }
        .min(last);
        if let Some(d) = &mut self.detail {
            d.offset = next
        } else {
            self.selected = (next != last).then_some(next)
        }
    }
}

fn short(s: &str) -> String {
    s.lines()
        .next()
        .unwrap_or_default()
        .chars()
        .take(160)
        .collect()
}
fn label(trace: &Trace, i: &Item) -> String {
    let end = i.end.map(|e| &trace.entries[e].record);
    let suffix = match end {
        Some(Record::Response { duration_ms, .. }) => format!(" · {duration_ms}ms"),
        Some(Record::RequestError {
            error, duration_ms, ..
        }) => format!(" · {error} · {duration_ms}ms"),
        Some(Record::ToolResult {
            status,
            duration_ms,
            ..
        }) => format!(" · {status} · {duration_ms}ms"),
        _ => " · …".into(),
    };
    match &trace.entries[i.start].record {
        Record::RunStart { mode } => format!("Task {} · {mode}", trace.entries[i.start].run_id),
        Record::UserMessage { input } => format!("User  {}", short(input)),
        Record::Request { step, attempt, .. } => {
            format!("Request   #{step} · attempt {attempt}{suffix}")
        }
        Record::Response { .. } => {
            let b = trace.block(i).unwrap();
            if b["type"] == "tool_use" {
                format!("{}{suffix}", jingwei::trace::tool_label(b))
            } else if b["thinking"].is_string() {
                "Thinking  · Enter to view".into()
            } else {
                format!(
                    "Assistant  {}",
                    short(b["text"].as_str().unwrap_or_default())
                )
            }
        }
        Record::Trim { count, .. } => format!("Trimmed {count} messages"),
        Record::RunEnd {
            status,
            duration_ms,
            ..
        } => format!("{status:?} · {duration_ms}ms"),
        _ => "".into(),
    }
}

fn details(t: &Trace, i: &Item) -> String {
    use std::fmt::Write;
    let mut s = label(t, i);
    let start = &t.entries[i.start];
    let _ = write!(
        s,
        "\nRun {} · seq {} · {}ms\n",
        start.run_id, start.seq, start.time_ms
    );
    let end = i.end.map(|e| &t.entries[e].record);
    match &start.record {
        Record::UserMessage { input } => s.push_str(input),
        Record::Request {
            messages,
            input_bytes,
            ..
        } => {
            let _ = write!(
                s,
                "Messages  {messages}\nInput bytes  {input_bytes}\nSettings  {}",
                serde_json::to_string_pretty(&t.header).unwrap()
            );
            if let Some(Record::Response {
                usage, stop_reason, ..
            }) = end
            {
                let _ = write!(
                    s,
                    "\nStop reason  {stop_reason}\nUsage\n{}",
                    serde_json::to_string_pretty(usage).unwrap()
                );
            }
        }
        Record::Response { step, .. } => {
            let b = t.block(i).unwrap();
            if b["type"] == "tool_use" {
                let args = &b["input"];
                let _ = writeln!(s, "Step {step} · Call {}", b["id"]);
                if b["name"] == "Edit" && args["old"].is_string() && args["new"].is_string() {
                    let _ = writeln!(s, "Path {}\nReplacement", args["path"]);
                    for (key, mark) in [("old", "-"), ("new", "+")] {
                        let text = args[key].as_str().unwrap();
                        if !text.is_empty() {
                            for line in text.split('\n') {
                                let _ = writeln!(s, "{mark} {line}");
                            }
                        }
                    }
                } else {
                    let _ = writeln!(s, "Input\n{}", serde_json::to_string_pretty(args).unwrap());
                }
                if let Some(Record::ToolResult { change, output, .. }) = end {
                    if let Some(c) = change {
                        let _ = writeln!(s, "Change\n{}", serde_json::to_string_pretty(c).unwrap());
                    }
                    let _ = write!(s, "Output\n{output}");
                } else {
                    s.push_str("No confirmed result")
                }
            } else {
                s.push_str(
                    b["thinking"]
                        .as_str()
                        .or_else(|| b["text"].as_str())
                        .unwrap_or_default(),
                )
            }
        }
        Record::RunEnd { error, steps, .. } => {
            let _ = write!(s, "Steps {steps}\n{}", error.as_deref().unwrap_or_default());
        }
        _ => s.push_str(&serde_json::to_string_pretty(&start.record).unwrap()),
    }
    s
}

fn field(v: &Value, k: &str) -> String {
    v[k].as_str().unwrap_or("—").to_owned()
}
fn arrange(n: &mut Navigation, t: &Trace, w: usize, page: usize) {
    n.page = page;
    if let Some(d) = &mut n.detail {
        let item = &t.items[d.item];
        if d.layout
            .as_ref()
            .is_none_or(|l| (l.width, l.end) != (w, item.end))
        {
            let pos = d
                .layout
                .as_ref()
                .and_then(|l| l.rows.get(d.offset))
                .map_or(0, |r| r.0);
            let layout = DetailLayout::new(&clean(&details(t, item)), w, item.end);
            d.offset = layout.row_at(pos);
            d.layout = Some(layout);
        }
        let rows = &d.layout.as_ref().unwrap().rows;
        d.offset = d.offset.min(rows.len().saturating_sub(page));
    } else {
        let cur = n.cursor(t.items.len());
        n.top = n
            .top
            .min(cur)
            .max((cur + 1).saturating_sub(page))
            .min(t.items.len().saturating_sub(page));
    }
}

pub fn render(app: &mut App, width: u16, height: u16) -> Vec<Line<'static>> {
    let w = usize::from(width).max(1);
    let h = usize::from(height);
    let t = &app.trace;
    let n = &mut app.navigation;
    let h1 = &t.header;
    let title = format!(
        "Trace · {} · {} → {} · {}",
        app.info.model,
        app.info.effort,
        field(h1, "wire_effort"),
        h1["id"].as_str().unwrap_or("in memory")
    );
    let mut lines = vec![Line::styled(truncate_cols(&clean(&title), w), THEME.strong)];
    let page = h.saturating_sub(2);
    arrange(n, t, w, page);
    let n = &app.navigation;
    let hint = if let Some(d) = &n.detail {
        let rows = &d.layout.as_ref().unwrap().rows;
        lines.extend(
            rows.iter()
                .skip(d.offset)
                .take(page)
                .map(|(_, s)| Line::from(s.clone())),
        );
        "↑↓ Scroll · Esc Back · Ctrl+O Conversation"
    } else {
        let cur = n.cursor(t.items.len());
        for (j, item) in t.items.iter().enumerate().skip(n.top).take(page) {
            let sec = item.elapsed_ms / 1000;
            let mark = if j == cur {
                Span::styled(SELECTED, THEME.focus)
            } else {
                Span::raw(" ")
            };
            let time = format!("{:02}:{:02}  ", sec / 60, sec % 60);
            let label = label(t, item).replace(char::is_control, " ");
            let failed = matches!(
                &t.entries[item.start].record,
                Record::RunEnd {
                    status: jingwei::Status::Failed,
                    ..
                }
            ) || matches!(
                item.end.map(|e| &t.entries[e].record),
                Some(Record::RequestError { .. })
            ) || matches!(item.end.map(|e|&t.entries[e].record),Some(Record::ToolResult{status,..}) if status=="error");
            let mut spans = vec![mark, Span::raw(" ")];
            let mut room = w.saturating_sub(2);
            if room >= time.len() + 8 {
                room -= time.len();
                spans.push(Span::styled(time, THEME.muted));
            }
            if failed {
                spans.push(Span::styled("! ", THEME.error));
                room = room.saturating_sub(2);
            }
            let label = truncate_cols(&label, room);
            if let Some(call) = t.block(item).filter(|b| b["type"] == "tool_use") {
                let (verb, rest) = label.split_at(label.find(' ').unwrap_or(label.len()));
                spans.push(Span::styled(
                    verb.to_owned(),
                    THEME.tool(call["name"].as_str().unwrap_or("")),
                ));
                spans.push(Span::styled(rest.to_owned(), THEME.secondary));
            } else {
                spans.push(Span::styled(label, THEME.text));
            }
            lines.push(Line::from(spans));
        }
        if t.items.is_empty() {
            lines.push(Line::from("No tasks yet"))
        }
        "↑↓ Select · Enter Details · g/G Top/Bottom · Ctrl+O Back"
    };
    lines.resize(h.saturating_sub(1), Line::default());
    if h > 0 {
        lines.push(Line::styled(truncate_cols(hint, w), THEME.muted))
    }
    lines
}

#[test]
fn detail_reflow_preserves_the_source_position() {
    let src = "one\n\n精卫填海\n0123456789";
    let old = DetailLayout::new(src, 4, None);
    let new = DetailLayout::new(src, 6, None);
    let pos = old.rows[3].0;
    assert_eq!(old.rows[3].1, "填海");
    assert_eq!(new.rows[new.row_at(pos)].1, "精卫填");
    assert_eq!(new.rows[new.row_at(old.rows[1].0)].1, "");
}
