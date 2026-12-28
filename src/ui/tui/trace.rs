//! Full-screen view of the current session. Selection is an absolute item
//! index so reading an older operation survives new records arriving.
use super::{conversation::clean, model::App};
use crate::ui::{truncate_cols, wrap_cols};
use crossterm::event::KeyCode;
use jingwei::{
    trace::{Item, Trace},
    Record,
};
use ratatui::{
    style::{Modifier, Style},
    text::Line,
};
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
    layout: Option<(usize, Option<usize>, Vec<String>)>,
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
                    .map_or(0, |(_, _, lines)| lines.len().saturating_sub(page)),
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
        Record::RunStart { input, .. } => {
            format!("Task {}   {}", trace.entries[i.start].run_id, short(input))
        }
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
        Record::RunStart { input, .. } => s.push_str(input),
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
    let mut lines = vec![Line::styled(
        truncate_cols(&clean(&title), w),
        Style::default().add_modifier(Modifier::BOLD),
    )];
    let page = h.saturating_sub(2);
    n.page = page;
    let hint = if let Some(d) = &mut n.detail {
        let item = &t.items[d.item];
        if d.layout
            .as_ref()
            .is_none_or(|(width, end, _)| (*width, *end) != (w, item.end))
        {
            let content = clean(&details(t, item))
                .split('\n')
                .flat_map(|l| wrap_cols(l, w))
                .collect();
            d.layout = Some((w, item.end, content));
        }
        let content = &d.layout.as_ref().unwrap().2;
        d.offset = d.offset.min(content.len().saturating_sub(page));
        lines.extend(
            content
                .iter()
                .skip(d.offset)
                .take(page)
                .cloned()
                .map(Line::from),
        );
        "↑↓ Scroll · Esc Back · Ctrl+O Conversation"
    } else {
        let cur = n.cursor(t.items.len());
        n.top = n
            .top
            .min(cur)
            .max((cur + 1).saturating_sub(page))
            .min(t.items.len().saturating_sub(page));
        for (j, item) in t.items.iter().enumerate().skip(n.top).take(page) {
            let sec = item.elapsed_ms / 1000;
            let marker = if j == cur { "❯" } else { " " };
            let text = format!(
                "{marker} {:02}:{:02}  {}",
                sec / 60,
                sec % 60,
                label(t, item)
            );
            let style = if j == cur {
                Style::default().add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            lines.push(Line::styled(
                truncate_cols(&text.replace(char::is_control, " "), w),
                style,
            ));
        }
        if t.items.is_empty() {
            lines.push(Line::from("No tasks yet"))
        }
        "↑↓ Select · Enter Details · g/G Top/Bottom · Ctrl+O Back"
    };
    lines.resize(h.saturating_sub(1), Line::default());
    if h > 0 {
        lines.push(Line::from(truncate_cols(hint, w)))
    }
    lines
}
