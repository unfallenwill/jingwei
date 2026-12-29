//! One summary per intent. Call bodies are formatted only on demand.
use super::{disp_width, fit, tail, THEME};
use crate::ui::{
    clean_line,
    tui::model::{Call, Group},
    wrap_cols,
};
use jingwei::Record;
use ratatui::{
    style::Style,
    text::{Line, Span},
};

const DETAIL_ROWS: usize = 7;

fn name(call: &Call) -> &str {
    call.request()["name"].as_str().unwrap_or("?")
}

fn target(call: &Call) -> String {
    let args = &call.request()["input"];
    let path = args["path"].as_str().unwrap_or(".");
    let label = if let Some(pattern) = args["pattern"].as_str() {
        format!("{pattern} in {path}")
    } else if let Some(n) = args["around"].as_u64().or_else(|| args["offset"].as_u64()) {
        format!("{path} · {n}")
    } else {
        path.into()
    };
    label.replace(char::is_control, " ")
}

fn arrow(open: bool) -> &'static str {
    if open {
        "▾ "
    } else {
        "▸ "
    }
}

fn push(line: &mut Line<'static>, text: &str, style: Style, w: usize) {
    let room = w.saturating_sub(line.width());
    if room != 0 && !text.is_empty() {
        line.push_span(Span::styled(fit(text, room), style));
    }
}

fn confirmed_change(call: &Call) -> Option<&serde_json::Value> {
    match call.outcome() {
        Some(Record::ToolResult {
            status,
            change: Some(change),
            ..
        }) if name(call) == "Edit" && status == "ok" && change["before"] != change["after"] => {
            Some(change)
        }
        _ => None,
    }
}

// Count only the replacement, excluding identical context lines on both sides.
fn replacement(call: &Call) -> (&str, &str, usize) {
    let input = &call.request()["input"];
    let mut old = input["old"].as_str().unwrap_or("");
    let mut new = input["new"].as_str().unwrap_or("");
    let mut skip = 0;
    while let Some((head, rest)) = old.split_once('\n') {
        let Some(after) = new.strip_prefix(head).and_then(|s| s.strip_prefix('\n')) else {
            break;
        };
        old = rest;
        new = after;
        skip += 1;
    }
    let suffix: usize = old
        .split_inclusive('\n')
        .rev()
        .zip(new.split_inclusive('\n').rev())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len())
        .sum();
    (&old[..old.len() - suffix], &new[..new.len() - suffix], skip)
}

// Group by what actually happened. A queued edit and a successful edit
// must never share a count, even if both target the same file.
fn action(call: &Call) -> (&'static str, Style) {
    let tool = name(call);
    match call.status() {
        "unknown" => ("Unconfirmed", THEME.warning),
        "pending" => (
            match tool {
                "Read" => "Read pending",
                "Grep" | "Glob" => "Search pending",
                "Edit" => "Edit pending",
                _ => "Pending",
            },
            THEME.muted,
        ),
        "skipped" => ("Skipped", THEME.muted),
        "ok" => match tool {
            "Read" => ("Read", THEME.tool(tool)),
            "Grep" | "Glob" => ("Searched", THEME.tool(tool)),
            "Edit" => match confirmed_change(call) {
                Some(c) => (
                    if c["before"].is_null() {
                        "Created"
                    } else {
                        "Edited"
                    },
                    THEME.tool(tool),
                ),
                _ => ("Unchanged", THEME.muted),
            },
            _ => ("Calls", THEME.muted),
        },
        _ => ("Failed", THEME.error),
    }
}

struct Action<'a> {
    label: &'static str,
    style: Style,
    example: &'a Call,
    count: usize,
}

pub(super) fn summary(group: &Group, open: bool, w: usize) -> Line<'static> {
    let mut line = Line::default();
    push(&mut line, &format!("  {}", arrow(open)), THEME.muted, w);
    let mut actions: Vec<Action> = Vec::new();
    for call in &group.calls {
        let (label, style) = action(call);
        if let Some(part) = actions.iter_mut().find(|p| p.label == label) {
            part.count += 1;
        } else {
            actions.push(Action {
                label,
                style,
                example: call,
                count: 1,
            });
        }
    }

    // Reserve the verbs and counts first. Spend the remaining columns on
    // targets, giving a confirmed edit priority on narrow screens.
    let mut available = w.saturating_sub(line.width());
    let mut targets = Vec::new();
    for (i, part) in actions.iter().enumerate() {
        let count = if part.count > 1 {
            format!(" ×{}", part.count)
        } else {
            String::new()
        };
        available = available
            .saturating_sub(usize::from(i > 0) * 3 + part.label.len() + disp_width(&count));
        targets.push((count, target(part.example)));
    }
    let edit = actions
        .iter()
        .position(|p| confirmed_change(p.example).is_some());
    let mut delta = None;
    if let Some(i) = edit {
        if actions[i].count == 1 && available >= 12 {
            let (old, new, _) = replacement(actions[i].example);
            let added = format!("  +{}", new.lines().count());
            let removed = format!(" −{}", old.lines().count());
            let cols = disp_width(&added) + disp_width(&removed);
            if available >= cols + 6 {
                available -= cols;
                delta = Some((added, removed));
            }
        }
    }
    let all = targets
        .iter()
        .map(|(_, s)| 1 + disp_width(s))
        .sum::<usize>()
        <= available;
    let main = edit.unwrap_or(0);
    for (i, (part, (count, label))) in actions.iter().zip(targets).enumerate() {
        if i > 0 {
            push(&mut line, " · ", THEME.muted, w);
        }
        push(&mut line, part.label, part.style, w);
        push(&mut line, &count, THEME.muted, w);
        if available > 1 && (all || i == main) {
            let text = tail(&label, available - 1);
            push(&mut line, &format!(" {text}"), THEME.secondary, w);
        }
        if edit == Some(i) {
            if let Some((added, removed)) = &delta {
                push(&mut line, added, THEME.added, w);
                push(&mut line, removed, THEME.removed, w);
            }
        }
    }
    line
}

pub(super) fn item(call: &Call, open: bool, last: bool, w: usize) -> Line<'static> {
    let (mark, style) = match call.status() {
        "unknown" => ("?", THEME.warning),
        "ok" => ("✓", THEME.muted),
        "pending" => ("…", THEME.active),
        "skipped" => ("–", THEME.muted),
        _ => ("×", THEME.error),
    };
    let verb = name(call);
    let mut line = Line::default();
    if w > 26 {
        push(
            &mut line,
            if last { "    └ " } else { "    ├ " },
            THEME.divider,
            w,
        );
    }
    push(&mut line, arrow(open), THEME.muted, w);
    push(&mut line, &format!("{mark} "), style, w);
    push(
        &mut line,
        &verb.replace(char::is_control, " "),
        THEME.tool(verb),
        w,
    );
    let duration = match call.outcome() {
        Some(Record::ToolResult { duration_ms, .. }) => format!("{duration_ms}ms"),
        _ => String::new(),
    };
    let space = w.saturating_sub(line.width() + 1);
    let time = !duration.is_empty() && space >= duration.len() + 12;
    let available = if time {
        space - duration.len() - 2
    } else {
        space
    };
    let label = tail(&target(call), available);
    push(&mut line, &format!(" {label}"), THEME.secondary, w);
    if time {
        let gap = w.saturating_sub(line.width() + duration.len());
        push(
            &mut line,
            &format!("{}{duration}", " ".repeat(gap)),
            THEME.muted,
            w,
        );
    }
    line
}

/// Sanitize each field and bound the *wrapped* preview. Full expansion uses
/// the original record, including any truncation markers from the tool.
pub(super) fn detail(call: &Call, w: usize, all: bool) -> (Vec<Line<'static>>, bool) {
    let mut rows = Vec::new();
    let indent = if w >= 28 {
        8
    } else if w >= 12 {
        4
    } else {
        0
    };
    let mut add = |prefix: &str, s: &str, style: Style| {
        let lead = if prefix.len() + indent + 2 <= w {
            prefix
        } else {
            ""
        };
        let cols = w.saturating_sub(indent + disp_width(lead));
        let mut first = true;
        for raw in s.split('\n') {
            for chunk in wrap_cols(&clean_line(raw), cols) {
                if !all && rows.len() > DETAIL_ROWS {
                    return;
                }
                let pad = if first {
                    first = false;
                    lead.to_owned()
                } else {
                    " ".repeat(disp_width(lead))
                };
                rows.push(Line::from(vec![
                    Span::styled(format!("{}{pad}", " ".repeat(indent)), style),
                    Span::styled(fit(&chunk, cols), style),
                ]));
            }
        }
    };
    let args = &call.request()["input"];
    let outcome = call.outcome();
    if let Some(change) = confirmed_change(call) {
        let (old, new, skip) = replacement(call);
        for (mark, style, fragment) in [("−", THEME.removed, old), ("+", THEME.added, new)] {
            for (offset, line) in
                fragment
                    .lines()
                    .enumerate()
                    .take(if all { usize::MAX } else { DETAIL_ROWS + 1 })
            {
                let number = change["line"]
                    .as_u64()
                    .map(|n| format!("{}  ", n.saturating_add((skip + offset) as u64)))
                    .unwrap_or_default();
                add(&format!("{number}{mark} "), line, style);
            }
        }
    }
    add("Input  ", &args.to_string(), THEME.secondary);
    if let Some(Record::ToolResult { output, .. }) = outcome {
        add("Output  ", output, THEME.text);
    } else {
        add("", "No confirmed result", THEME.muted);
    }
    let more = rows.len() > DETAIL_ROWS;
    if !all {
        rows.truncate(DETAIL_ROWS);
    }
    (rows, more)
}
