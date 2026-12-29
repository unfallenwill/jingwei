//! One summary per intent. Call bodies are formatted only on demand.
use super::{disp_width, fit, tail, theme, tr};
use crate::ui::{clean_line, tui::model::Call, wrap_cols};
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

pub(super) fn description(call: &Call, w: usize) -> Option<Line<'static>> {
    let s = call.request()["input"]["description"].as_str()?.trim();
    if s.is_empty() {
        return None;
    }
    let clean = s
        .chars()
        .take(w)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>();
    Some(Line::styled(
        fit(&format!("  {clean}"), w),
        theme().secondary,
    ))
}

pub(super) fn summary(calls: &[Call], open: bool, w: usize) -> Line<'static> {
    use std::collections::HashSet;
    let (mut reads, mut edits, mut created) = (HashSet::new(), HashSet::new(), HashSet::new());
    let (mut searches, mut failed, mut pending, mut unknown, mut unchanged, mut skipped) =
        (0, 0, 0, 0, 0, 0);
    for call in calls {
        let path = call.request()["input"]["path"].as_str().unwrap_or("?");
        match call.status() {
            "pending" => pending += 1,
            "unknown" => unknown += 1,
            "skipped" => skipped += 1,
            "ok" => match name(call) {
                "Read" => {
                    reads.insert(path);
                }
                "Edit" => match confirmed_change(call) {
                    Some(c) if c["before"].is_null() => {
                        created.insert(path);
                    }
                    Some(_) if !created.contains(path) => {
                        edits.insert(path);
                    }
                    Some(_) => (),
                    None => unchanged += 1,
                },
                _ => searches += 1,
            },
            _ => failed += 1,
        }
    }
    let mut line = Line::default();
    push(&mut line, &format!("  {}", arrow(open)), theme().muted, w);
    let mut first = true;
    let mut part = |label: &str, n: usize, example: Option<&str>, style: Style| {
        if n == 0 {
            return;
        }
        if !first {
            push(&mut line, tr(", ", "，"), theme().muted, w);
        }
        first = false;
        push(&mut line, label, style, w);
        let room = w.saturating_sub(line.width() + 1);
        if let (1, Some(path)) = (n, example) {
            let path = path.replace(char::is_control, " ");
            push(
                &mut line,
                &format!(" {}", tail(&path, room.min(28))),
                theme().secondary,
                w,
            );
        } else {
            let unit = if example.is_some() {
                tr(" files", " 个文件")
            } else {
                tr(if n == 1 { " time" } else { " times" }, " 次")
            };
            push(
                &mut line,
                &format!(" {n}"),
                style.add_modifier(ratatui::style::Modifier::BOLD),
                w,
            );
            push(&mut line, unit, style, w);
        }
    };
    part(tr("Unconfirmed", "未确认"), unknown, None, theme().warning);
    part(tr("Failed", "失败"), failed, None, theme().error);
    for (label, paths) in [
        (tr("Created", "新建了"), created),
        (tr("Edited", "修改了"), edits),
        (tr("Read", "读取了"), reads),
    ] {
        part(
            label,
            paths.len(),
            paths.iter().next().copied(),
            theme().muted,
        );
    }
    for (label, n) in [
        (tr("Searched", "搜索了"), searches),
        (tr("Pending", "等待执行"), pending),
        (tr("Skipped", "已跳过"), skipped),
        (tr("Unchanged", "无变化"), unchanged),
    ] {
        part(label, n, None, theme().muted);
    }
    let mut changes = calls.iter().filter(|c| confirmed_change(c).is_some());
    if let (Some(call), None) = (changes.next(), changes.next()) {
        let (old, new, _) = replacement(call);
        let delta = format!("  +{} −{}", new.lines().count(), old.lines().count());
        if line.width() + disp_width(&delta) <= w {
            push(&mut line, &delta, theme().muted, w);
        }
    }
    if calls.is_empty() {
        push(&mut line, tr("Earlier reply", "中间回复"), theme().muted, w);
    }
    line
}

pub(super) fn item(call: &Call, open: bool, labeled: bool, w: usize) -> Line<'static> {
    let (mark, style) = match call.status() {
        "unknown" => ("?", theme().warning),
        "ok" => ("✓", theme().muted),
        "pending" => ("…", theme().active),
        "skipped" => ("–", theme().muted),
        _ => ("×", theme().error),
    };
    let verb = name(call);
    let mut line = Line::default();
    if labeled {
        push(
            &mut line,
            if open { "  ▾  " } else { "  └  " },
            theme().secondary,
            w,
        );
        if call.status() != "ok" {
            push(&mut line, &format!("{mark} "), style, w);
        }
    } else {
        if w > 26 {
            push(&mut line, "      ", theme().divider, w);
        }
        push(&mut line, arrow(open), theme().muted, w);
        push(&mut line, &format!("{mark} "), style, w);
    }
    push(
        &mut line,
        &verb.replace(char::is_control, " "),
        theme().secondary,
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
    push(&mut line, &format!(" {label}"), theme().secondary, w);
    if time {
        let gap = w.saturating_sub(line.width() + duration.len());
        push(
            &mut line,
            &format!("{}{duration}", " ".repeat(gap)),
            theme().muted,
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
        for (mark, style, fragment) in [("−", theme().removed, old), ("+", theme().added, new)] {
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
    add(
        tr("Input  ", "参数  "),
        &args.to_string(),
        theme().secondary,
    );
    if let Some(Record::ToolResult { output, .. }) = outcome {
        add(tr("Output  ", "结果  "), output, theme().text);
    } else {
        add("", tr("No confirmed result", "结果未确认"), theme().muted);
    }
    let more = rows.len() > DETAIL_ROWS;
    if !all {
        rows.truncate(DETAIL_ROWS);
    }
    (rows, more)
}
