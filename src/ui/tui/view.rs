//! Layout shared by the interactive transcript and the fixed composer.
use super::{
    conversation::{clean, text},
    model::{App, Completion, Phase, Row, Task},
};
use super::{markdown, theme::*};
use crate::ui::{disp_width, elapsed_str, truncate_cols, wrap_cols, Usage};

use ratatui::{
    style::Style,
    text::{Line, Span},
};
mod operations;
mod transcript;
pub(super) use transcript::Transcript;

/// 26156 → "26.2k"; 2_600_000 → "2.6M"; small counts stay exact.
fn humanize(n: u64) -> String {
    if n < 1000 {
        format!("{n}")
    } else if n < 1_000_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    }
}

/// Session cache hit rate, to two decimals: `None` until cache traffic
/// exists — a permanent "0.00%" on non-caching endpoints is noise. The
/// first write (cache being built, nothing hit yet) does count: that
/// "0.00%" is then the truth and the change.
fn cache_pct(total: &Usage) -> Option<f64> {
    let read = total.context_in();
    (read > 0 && (total.cache_read > 0 || total.cache_write > 0))
        .then(|| total.cache_read as f64 * 100.0 / read as f64)
}

/// Keep identity on the left and usage on the right. On narrow terminals
/// drop identity first, then cache, to preserve the context gauge.
fn status_row(app: &App, w: usize) -> Line<'static> {
    let info = &app.info;
    let mut identity = Line::default();
    if !info.model.is_empty() {
        identity.push_span(Span::styled(
            info.model.replace(char::is_control, " "),
            theme().secondary,
        ));
    }
    if !info.effort.is_empty() {
        if !identity.spans.is_empty() {
            identity.push_span(Span::styled(SEPARATOR, theme().muted));
        }
        identity.push_span(Span::styled(info.effort, theme().muted));
    }
    let mut usage = Line::default();
    let used = app.status.turn.context_in();
    if info.context_limit > 0 && used > 0 {
        // Warn at 90% using the actual count, independent of display rounding.
        let near_limit = used >= info.context_limit - info.context_limit / 10;
        let label = format!(
            "{} {}/{}",
            tr("ctx", "上下文"),
            humanize(used),
            humanize(info.context_limit)
        );
        let gauge = if near_limit {
            Span::styled(format!("! {label}"), theme().warning)
        } else {
            Span::styled(label, theme().muted)
        };
        if gauge.width() > w {
            return Line::default();
        }
        usage.push_span(gauge);
    }
    if let Some(rate) = cache_pct(&app.status.total) {
        let suffix = if usage.spans.is_empty() {
            ""
        } else {
            SEPARATOR
        };
        let cache = Span::styled(
            format!("{} {rate:.2}%{suffix}", tr("cache", "缓存")),
            theme().muted,
        );
        if cache.width() + usage.width() <= w {
            usage.spans.insert(0, cache);
        }
    }
    let space = w.saturating_sub(identity.width() + usage.width());
    if !identity.spans.is_empty() && space >= 4 {
        identity.spans.insert(0, Span::raw("  "));
    } else if !usage.spans.is_empty() || identity.width() > w {
        identity = Line::default();
    } else {
        return identity;
    }
    identity.push_span(Span::raw(" ".repeat(w - identity.width() - usage.width())));
    identity.spans.extend(usage.spans);
    identity
}

/// Activity, composer and status bar share the bottom of the terminal.
#[derive(Debug, Clone)]
pub struct Pane {
    pub lines: Vec<Line<'static>>,
    /// The terminal cursor on the input row, relative to the pane.
    pub cursor: Option<Cursor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cursor {
    pub row: u16,
    pub col: u16,
}

/// Ratatui skips zero-width lines. A space lets the background cover the row.
fn padding(style: Style) -> Line<'static> {
    Line::styled(" ", style)
}

fn composer_edge(w: usize, theme: &Theme) -> Line<'static> {
    if theme.input.bg.is_some() {
        padding(theme.input)
    } else {
        Line::styled(RULE.repeat(w), theme.divider)
    }
}

fn fit(s: &str, w: usize) -> String {
    if w == 0 {
        return String::new();
    }
    if disp_width(s) <= w {
        s.into()
    } else {
        truncate_cols(s, w + 1)
    }
}

fn tail(s: &str, w: usize) -> String {
    use unicode_segmentation::UnicodeSegmentation;
    if disp_width(s) <= w {
        return s.to_owned();
    }
    if w == 0 {
        return String::new();
    }
    let mut left = w - 1;
    let mut start = s.len();
    for (i, g) in s.grapheme_indices(true).rev() {
        let n = disp_width(g);
        if n > left {
            break;
        }
        left -= n;
        start = i;
    }
    format!("…{}", &s[start..])
}

fn assistant_lines(source: &str, w: usize, out: &mut Vec<Line<'static>>) {
    let start = out.len();
    let indent = inset(w);
    markdown::render(source.trim_end(), w - indent, theme(), out);
    assistant_inset(&mut out[start..], w, true);
}

fn assistant_inset(lines: &mut [Line<'static>], w: usize, mut first: bool) {
    if inset(w) > 0 {
        for line in lines {
            if !line.spans.is_empty() {
                let prefix = if first && !line.spans[0].content.starts_with(BULLET) {
                    BULLET
                } else {
                    "  "
                };
                line.spans.insert(0, Span::styled(prefix, theme().strong));
                first = false;
            }
        }
    }
}

fn activity(app: &App, w: usize, h: usize) -> Vec<Line<'static>> {
    let mut lines = vec![];
    let Some(task) = &app.status.task else {
        return lines;
    };
    let room = h.saturating_sub(4);
    if room == 0 || task.recorded_end {
        return lines;
    }
    lines.push(activity_status(app, task, w));
    if room > 1 {
        if let Some(first) = task.queued.front() {
            let more = task.queued.len() - 1;
            let suffix = if more > 0 {
                format!(" (+{more})")
            } else {
                String::new()
            };
            let label = format!(
                "{} · {}",
                tr("⏳ queued", "排队中"),
                first.replace(char::is_control, " ")
            );
            let preview = fit(&label, w.saturating_sub(suffix.len()));
            lines.push(Line::styled(
                fit(&format!("{preview}{suffix}"), w),
                theme().secondary,
            ))
        }
    }
    lines
}

fn activity_status(app: &App, task: &Task, w: usize) -> Line<'static> {
    let duration = format!(" · {}", elapsed_str(task.elapsed));
    let show_time = w >= disp_width(&duration) + 4;
    let width = w.saturating_sub(if show_time { disp_width(&duration) } else { 0 });
    let label = if app.cancel_sent {
        tr("Cancelling", "已请求停止").into()
    } else {
        match &task.phase {
            Phase::Waiting => tr("Waiting for model", "等待模型响应").into(),
            Phase::Thinking => tr("Thinking", "正在思考").into(),
            Phase::Responding => tr("Responding", "正在回复").into(),
            Phase::Finishing => tr("Finishing", "正在结束").into(),
            Phase::Retrying { attempt, limit } => {
                format!("{} {attempt}/{limit}", tr("Retrying request", "重试请求"))
            }
            Phase::Tool(id) => {
                let call = app.trace.call(id);
                let action = match call.and_then(|c| c["name"].as_str()) {
                    Some("Read") => tr("Reading", "正在读取"),
                    Some("Edit") => tr("Editing", "正在修改"),
                    Some("Glob") => tr("Finding", "正在查找"),
                    Some("Grep") => tr("Searching", "正在搜索"),
                    _ => tr("Running", "正在执行"),
                };
                let target = call
                    .and_then(|c| {
                        c["input"]["pattern"]
                            .as_str()
                            .or_else(|| c["input"]["path"].as_str())
                    })
                    .unwrap_or("")
                    .replace(char::is_control, " ");
                format!(
                    "{action} {}",
                    tail(&target, width.saturating_sub(3 + disp_width(action)))
                )
            }
        }
    };
    let style = if app.cancel_sent || matches!(task.phase, Phase::Retrying { .. }) {
        theme().warning
    } else {
        theme().active
    };
    let mut status = Line::from(Span::styled(fit(&format!("◆ {label}"), width), style));
    if show_time {
        status.push_span(Span::styled(duration, theme().muted));
    }
    let hint = if app.cancel_sent {
        tr("Ctrl+C Exit", "Ctrl+C 退出")
    } else {
        tr("Ctrl+C Cancel", "Ctrl+C 停止")
    };
    let spare = w.saturating_sub(status.width() + disp_width(hint));
    if spare >= 2 {
        status.push_span(Span::styled(
            format!("{}{hint}", " ".repeat(spare)),
            theme().muted,
        ));
    }
    status
}

fn footer(app: &App, w: usize) -> Line<'static> {
    let hint = if let Some(menu) = &app.completion {
        if menu.explicit {
            tr(
                "Enter Execute  ↑↓ Select  Esc Close",
                "Enter 执行  ↑↓ 选择  Esc 收起",
            )
        } else {
            tr(
                "Tab Complete  ↑↓ Select  Esc Close",
                "Tab 补全  ↑↓ 选择  Esc 收起",
            )
        }
    } else if app.cancel_sent || app.status.task.as_ref().is_some_and(|t| t.recorded_end) {
        tr("Finishing · Draft kept", "正在结束 · 已保留草稿")
    } else if app.working() {
        if app.input.text.trim_start().starts_with('/') {
            tr("Commands unavailable while running", "运行期间无法执行命令")
        } else {
            tr("Enter Queue  Ctrl+O Tools", "Enter 加入队列  Ctrl+O 过程")
        }
    } else {
        tr(
            "Enter Send  / Commands  Ctrl+J Newline  Ctrl+O Tools",
            "Enter 发送  / 命令  Ctrl+J 换行  Ctrl+O 过程",
        )
    };
    let hint = if disp_width(hint) + 2 > w && !app.working() && app.completion.is_none() {
        tr("Enter Send  / Commands", "Enter 发送  / 命令")
    } else {
        hint
    };
    let mut line = Line::styled(fit(&format!("  {hint}"), w), theme().muted);
    let room = w.saturating_sub(line.width());
    if room > 5 {
        let rest = status_row(app, room - 2);
        line.push_span(Span::raw("  "));
        line.spans.extend(rest.spans);
    }
    line
}

pub fn pane(app: &App, w: u16, h: u16) -> Pane {
    let w = w.max(1) as usize;
    let h = h.max(1) as usize;
    let menu = app
        .completion
        .as_ref()
        .filter(|_| h > 4)
        .map(|c| menu_rows(c, w, (h - 4).min(MENU_ROWS)))
        .unwrap_or_default();
    let mut lines = activity(app, w, h - menu.len());
    lines.extend(menu);
    // Keep a row of the canvas above the composer. On very small screens
    // leave space for at least one line of the conversation first.
    if !lines.is_empty() && h > lines.len() + 5 {
        lines.push(Line::default());
    }
    if h >= 4 {
        lines.push(composer_edge(w, theme()));
    }
    let reserve = if !app.rows.is_empty() || app.working() {
        2
    } else {
        0
    };
    let cap = h
        .saturating_sub(lines.len() + 2 + reserve)
        .min(h / 3)
        .clamp(1, 8);
    let (rows, caret_row, caret_col) = input_rows(app, w, cap);
    let cursor = Some(Cursor {
        row: (lines.len() + caret_row) as u16,
        col: caret_col.min(w - 1) as u16,
    });
    lines.extend(rows);

    if h >= 3 {
        lines.push(composer_edge(w, theme()));
    }
    if h >= 2 {
        lines.push(footer(app, w));
    }
    Pane { lines, cursor }
}

fn menu_rows(c: &Completion, w: usize, limit: usize) -> Vec<Line<'static>> {
    if c.candidates.is_empty() {
        return vec![Line::styled(
            fit(
                &format!("  ({} /{})", tr("no matches for", "无匹配命令"), c.prefix),
                w,
            ),
            theme().muted,
        )];
    }
    let start = (c.selected + 1).saturating_sub(limit);
    c.candidates
        .iter()
        .enumerate()
        .skip(start)
        .take(limit)
        .map(|(i, item)| {
            let selected = i == c.selected;
            let label = fit(
                &item.label.replace(char::is_control, " "),
                w.saturating_sub(INDENT),
            );
            let room = w.saturating_sub(INDENT + disp_width(&label) + INDENT);
            let mut spans = vec![
                if selected {
                    Span::styled(SELECTED, theme().focus)
                } else {
                    Span::raw(" ")
                },
                Span::raw(" "),
                Span::styled(
                    label,
                    if selected {
                        theme().strong
                    } else {
                        theme().text
                    },
                ),
            ];
            if !item.description.is_empty() && room > 0 {
                spans.push(Span::styled(
                    format!("  {}", fit(&item.description, room)),
                    theme().muted,
                ));
            }
            Line::from(spans)
        })
        .collect()
}

// Leave space for a wide grapheme and use the same inset when the draft is sent.
fn inset(w: usize) -> usize {
    if w >= INDENT + 2 {
        INDENT
    } else {
        0
    }
}

fn user_line(text: &str, w: usize, style: Style) -> Line<'static> {
    Line::styled(format!("{}{text}", " ".repeat(inset(w))), style)
}

fn draft_line(text: String, w: usize, first: bool, theme: &Theme) -> Line<'static> {
    // The prompt occupies the existing inset. It never enters the draft,
    // cursor offsets, input history or the submitted message.
    if first && inset(w) > 0 {
        Line::from(vec![Span::styled(PROMPT, theme.prompt), Span::raw(text)]).style(theme.input)
    } else {
        user_line(&text, w, theme.input)
    }
}

fn user_text_width(w: usize) -> usize {
    // Give up the right padding before losing room for two wide glyphs.
    let room = w - inset(w);
    room - room.saturating_sub(4).min(INDENT)
}

fn user_message(text: &str, w: usize, style: Style, out: &mut Vec<Line<'static>>) {
    if style.bg.is_some() {
        out.push(padding(style));
    }
    let mut first = true;
    for line in clean(text).split('\n') {
        for chunk in wrap_cols(line, user_text_width(w)) {
            if first && inset(w) > 0 {
                out.push(
                    Line::from(vec![Span::styled(PROMPT, theme().muted), Span::raw(chunk)])
                        .style(style),
                );
            } else {
                out.push(user_line(&chunk, w, style));
            }
            first = false;
        }
    }
    if style.bg.is_some() {
        out.push(padding(style));
    }
}

/// Soft wrap at grapheme boundaries. Only allocate text for visible rows.
fn input_rows(app: &App, w: usize, cap: usize) -> (Vec<Line<'static>>, usize, usize) {
    use unicode_segmentation::UnicodeSegmentation;
    let full = &app.input.text;
    let at = app.input.caret();
    // At most cap physical lines on either side can affect the visible rows.
    let first = full[..at]
        .rmatch_indices('\n')
        .nth(cap - 1)
        .map_or(0, |(i, _)| i + 1);
    let last = full[at..]
        .match_indices('\n')
        .nth(cap)
        .map_or(full.len(), |(i, _)| at + i);
    let text = &full[first..last];
    let caret = at - first;
    let avail = user_text_width(w);
    let mut rows = Vec::new();
    let mut start = 0;
    let mut cols = 0;
    let mut cursor = (0, 0);
    for (at, g) in text.grapheme_indices(true) {
        let width = disp_width(g).max(1);
        if g != "\n" && cols > 0 && cols + width > avail {
            rows.push(&text[start..at]);
            start = at;
            cols = 0;
        }
        if at == caret {
            cursor = (rows.len(), cols)
        }
        if g == "\n" {
            rows.push(&text[start..at]);
            start = at + 1;
            cols = 0;
        } else {
            cols += width;
        }
    }
    if caret == text.len() {
        if cols >= avail {
            rows.push(&text[start..]);
            start = text.len();
            cols = 0;
        }
        cursor = (rows.len(), cols);
    }
    rows.push(&text[start..]);
    let top = rows.len().saturating_sub(cap).min(cursor.0);
    let lines = rows
        .into_iter()
        .skip(top)
        .take(cap)
        .enumerate()
        .map(|(i, row)| draft_line(fit(row, avail), w, i == 0, theme()))
        .collect();
    (lines, cursor.0 - top, inset(w) + cursor.1)
}

/// Render only the window into history. The composer remains anchored while
/// selections, the live response and earlier task disclosures move above it.
pub(super) fn frame(app: &mut App, w: u16, h: u16) -> Pane {
    let mut bottom = pane(app, w, h);
    let room = (h as usize).saturating_sub(bottom.lines.len());
    let gap = usize::from(room >= 2);
    let preview = app.status.task.as_ref().map_or("", |t| t.preview.as_str());
    let mut lines = app
        .messages
        .render(&app.rows, preview, w.max(1) as usize, room - gap);
    lines.resize(room, Line::default());
    if let Some(c) = &mut bottom.cursor {
        c.row += room as u16;
    }
    if app.messages.is_focused() {
        bottom.cursor = None;
    }
    app.messages.hint_row = None;
    if h >= 2 {
        if let Some(hint) = app.messages.hint() {
            let line = Line::styled(fit(hint, w as usize), theme().muted);
            if gap > 0 && !app.messages.is_focused() {
                app.messages.hint_row = Some(room - 1);
                lines[room - 1] = line;
            } else {
                app.messages.hint_row = Some(h as usize - 1);
                *bottom.lines.last_mut().unwrap() = line;
            }
        }
    }
    lines.extend(bottom.lines);
    Pane {
        lines,
        cursor: bottom.cursor,
    }
}

#[cfg(test)]
pub(super) fn flush_lines(app: &App, w: usize, from: usize) -> Vec<Line<'static>> {
    app.messages.snapshot(&app.rows, w, from)
}

#[cfg(test)]
fn transcript_tail(app: &App, w: usize, n: usize) -> Vec<Line<'static>> {
    let mut lines = flush_lines(app, w, 0);
    lines.drain(..lines.len().saturating_sub(n));
    lines
}

fn row_lines(row: &Row, w: usize, out: &mut Vec<Line<'static>>) {
    match row {
        Row::UserMessage(t) => user_message(t, w, theme().user, out),

        Row::File(kind, path, note) => {
            let note = if w >= disp_width(note) + 12 {
                note.as_str()
            } else {
                ""
            };
            let cols = w.saturating_sub(disp_width(note) + 4);
            let path = tail(&path.replace(char::is_control, " "), cols);
            let gap = " ".repeat(cols.saturating_sub(disp_width(&path)));
            let mark = if kind == "!" {
                theme().warning
            } else if kind == "↺" {
                theme().muted
            } else {
                theme().secondary
            };
            out.push(Line::from(vec![
                Span::styled(format!("{kind}  "), mark),
                Span::styled(path, theme().secondary),
                Span::styled(format!("{gap} {note}"), theme().muted),
            ]))
        }
        Row::Note(sev, t) => {
            let (label, style) = match sev {
                crate::ui::Sev::Err => (tr("Error  ", "错误  "), theme().error),
                crate::ui::Sev::Warn => (tr("Warning  ", "警告  "), theme().warning),
            };
            let mut first = true;
            let prefix = if w > disp_width(label) + 1 {
                disp_width(label)
            } else {
                out.extend(
                    wrap_cols(label.trim(), w)
                        .into_iter()
                        .map(|s| Line::styled(s, style)),
                );
                0
            };
            for line in clean(t).split('\n') {
                for text in wrap_cols(line, w - prefix) {
                    let head = if first && prefix > 0 {
                        label.to_owned()
                    } else {
                        " ".repeat(prefix)
                    };
                    out.push(Line::from(vec![
                        Span::styled(head, style),
                        Span::styled(text, theme().text),
                    ]));
                    first = false;
                }
            }
        }
        Row::Assistant(t) => assistant_lines(&text(t), w, out),
        Row::Group(_) | Row::Report(_) => {
            unreachable!("interactive rows are laid out by the transcript")
        }
        Row::Line(t) | Row::Summary(t) => {
            let (style, padding) = if matches!(row, Row::Summary(_)) {
                (theme().muted, inset(w))
            } else {
                (theme().text, 0)
            };
            for l in clean(t).split('\n') {
                out.extend(
                    wrap_cols(l, w - padding)
                        .into_iter()
                        .map(|s| Line::styled(format!("{}{s}", " ".repeat(padding)), style)),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::input::{dismiss_completion, set_completion};
    use super::super::model::{App, CompletionItem, CompletionKind};
    use super::super::update::{update, Action, Ev};
    use super::*;
    use crate::ui::Msg;
    use crate::ui::Usage;
    use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers};

    /// The width bar_text was pinned against before it learned the pane's.
    const BAR_W: usize = 76;

    fn bar_text(app: &App, w: usize) -> String {
        status_row(app, w).to_string()
    }

    /// A handful of slash commands the menu renders one-per-row. Used to
    /// exercise the layout (where the menu lands relative to the frame)
    /// without touching settings .
    fn fake_completion_candidates() -> Vec<CompletionItem> {
        vec![
            CompletionItem {
                insert: "effort".into(),
                label: "/effort".into(),
                description: "change effort".into(),
                trailing_space: true,
            },
            CompletionItem {
                insert: "quit".into(),
                label: "/quit".into(),
                description: "leave".into(),
                trailing_space: false,
            },
            CompletionItem {
                insert: "model".into(),
                label: "/model".into(),
                description: "switch model".into(),
                trailing_space: true,
            },
            CompletionItem {
                insert: "help".into(),
                label: "/help".into(),
                description: "show help".into(),
                trailing_space: true,
            },
            CompletionItem {
                insert: "help".into(),
                label: "/help".into(),
                description: "show this menu".into(),
                trailing_space: false,
            },
        ]
    }

    fn key(code: KeyCode, mods: KeyModifiers) -> Ev {
        Ev::Key(KeyEvent {
            code,
            modifiers: mods,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        })
    }

    fn type_str(a: &mut App, s: &str) {
        for c in s.chars() {
            update(a, key(KeyCode::Char(c), KeyModifiers::NONE));
        }
    }

    fn texts_of(lines: &[Line<'static>]) -> Vec<String> {
        lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.clone())
                    .collect::<String>()
            })
            .collect()
    }

    // ---- the status bar's text ----

    /// An app whose static facts are known: model, both limits.
    fn informed(a: &mut App) -> &mut App {
        a.info = super::super::model::Info {
            model: "test-model".into(),
            effort: "",
            context_limit: 1_000_000,
        };
        a
    }

    #[test]
    fn f2_leaves_the_editor_and_history_focus_unchanged() {
        let mut a = App::new();
        informed(&mut a);
        type_str(&mut a, "draft");
        for editing in [true, false] {
            if !editing {
                update(&mut a, key(KeyCode::PageUp, KeyModifiers::NONE));
            }
            let before = frame(&mut a, 100, 24);
            assert_eq!(before.cursor.is_some(), editing);
            update(&mut a, key(KeyCode::F(2), KeyModifiers::NONE));
            let after = frame(&mut a, 100, 24);
            assert_eq!(after.cursor, before.cursor);
            assert_eq!(after.lines, before.lines);
            assert!(!after.lines.last().unwrap().to_string().contains("F2"));
        }
        update(&mut a, key(KeyCode::End, KeyModifiers::NONE));
        assert!(frame(&mut a, 100, 24).cursor.is_some());
        assert_eq!(a.input.text, "draft");
    }

    #[test]
    fn bar_segments_appear_as_data_arrives() {
        // nothing known, nothing happening: the bar says nothing
        assert_eq!(bar_text(&App::new(), BAR_W), "");
        // Before the first request the bar shows only the model.
        let mut a = App::new();
        informed(&mut a);
        let bar = bar_text(&a, BAR_W);
        assert_eq!(bar.trim_end(), "  test-model");
        assert_eq!(disp_width(&bar), BAR_W);
        // traffic without cache: still no cache segment (a permanent
        // "cache 0.00%" on non-caching endpoints is noise) — and the session
        // totals are not bar material at all
        a.status.total = Usage {
            input: 4600,
            output: 336,
            ..Usage::default()
        };
        assert!(
            !bar_text(&a, BAR_W).contains("cache"),
            "{}",
            bar_text(&a, BAR_W)
        );
        assert!(
            !bar_text(&a, BAR_W).contains("total"),
            "{}",
            bar_text(&a, BAR_W)
        );
        a.status.total = Usage {
            input: 26_156,
            output: 336,
            cache_read: 25_344,
            cache_write: 1188,
        };
        let bar = bar_text(&a, BAR_W);
        assert!(
            bar.contains("cache 48.10%"),
            "25344/(26156+25344+1188) = 48.10%: {bar}"
        );
        assert!(!bar.contains("total"), "session totals left the bar: {bar}");
        // a finished request sizes the next one: the ctx gauge reads the
        // last request's context against the limit
        a.status.turn = Usage {
            input: 2000,
            cache_read: 43_000,
            ..Usage::default()
        };
        assert!(
            bar_text(&a, BAR_W).contains("ctx 45.0k/1.0M"),
            "{}",
            bar_text(&a, BAR_W)
        );
    }

    #[test]
    fn context_warning_uses_unrounded_usage_and_spares_the_rest_of_the_status_bar() {
        let mut app = App::new();
        informed(&mut app);
        app.info.effort = "high";
        app.status.turn.input = 899_999;
        let bar = status_row(&app, 80);
        assert!(!bar.to_string().contains('!'));
        assert_eq!(
            bar.spans
                .iter()
                .find(|s| s.content == "test-model")
                .unwrap()
                .style,
            theme().secondary
        );
        assert_eq!(
            bar.spans
                .iter()
                .find(|s| s.content == "high")
                .unwrap()
                .style,
            theme().muted
        );
        app.status.turn.cache_read = 1;
        for w in [20, 40, 80, 120] {
            let bar = status_row(&app, w);
            assert_eq!(bar.width(), w);
            let highlighted: Vec<_> = bar
                .spans
                .iter()
                .filter(|s| s.style == theme().warning)
                .collect();
            assert_eq!(highlighted.len(), 1);
            assert_eq!(highlighted[0].content, "! ctx 900.0k/1.0M");
        }
    }

    #[test]
    fn activity_is_stable_before_the_first_second() {
        let mut app = App::new();
        update(&mut app, Ev::Msg(Msg::TaskBegin));
        let first = activity(&app, 80, 24).remove(0);
        for index in 0..4 {
            app.status.task.as_mut().unwrap().elapsed =
                std::time::Duration::from_millis(index as u64 * 240);
            let row = activity(&app, 80, 24).remove(0);
            assert_eq!(row, first);
            assert_eq!(row.width(), first.width());
            assert_eq!(&row.spans[1..], &first.spans[1..]);
        }
    }

    #[test]
    fn bar_sheds_identity_then_cache_then_ctx() {
        let mut a = App::new();
        informed(&mut a);
        a.status.turn = Usage {
            input: 45_000,
            output: 900,
            ..Usage::default()
        };
        a.status.total = Usage {
            input: 45_000,
            output: 900,
            cache_read: 20_000,
            ..Usage::default()
        };

        // A wide bar keeps the model on the left and usage on the right.
        let wide = bar_text(&a, 120);
        assert!(wide.starts_with("  test-model"), "{wide}");
        assert!(wide.ends_with("cache 30.77% · ctx 45.0k/1.0M"), "{wide}");
        assert_eq!(disp_width(&wide), 120);

        // Drop the model first when space is limited.
        let mid = bar_text(&a, 38);
        assert_eq!(mid.trim_start(), "cache 30.77% · ctx 45.0k/1.0M");

        // narrower still: then the cache rate — the ctx gauge is
        // the ledger's last survivor, the one reading that changes what
        // you do next
        let tighter = bar_text(&a, 35);
        assert!(
            tighter.contains("cache 30.77%") && tighter.contains("ctx"),
            "{tighter}"
        );
        let tight = bar_text(&a, 20);
        assert!(!tight.contains("cache"), "cache sheds before ctx: {tight}");
        assert!(tight.contains("ctx 45.0k/1.0M"), "{tight}");

        // nothing left to shed: the bar says nothing rather than lie
        assert_eq!(bar_text(&a, 10), "");

        // the one-physical-row law holds through every width
        for w in [10, 20, 35, 50, 120] {
            assert!(disp_width(&bar_text(&a, w)) <= w, "w={w}");
        }
    }
    #[test]
    fn transcript_tail_takes_the_last_rows_at_the_new_width() {
        let mut a = App::new();
        for i in 0..30 {
            update(&mut a, Ev::Msg(Msg::Banner(format!("row {i}"))));
        }
        // the newest `n` rows, in order
        assert_eq!(
            texts_of(&transcript_tail(&a, 40, 4)),
            vec!["row 26", "row 27", "row 28", "row 29"]
        );
        // more asked than there is: the whole transcript
        assert_eq!(transcript_tail(&a, 40, 999).len(), 30);
        // at a width that wraps, the tail is a suffix of the *wrapped* rows
        let wrapped = texts_of(&transcript_tail(&a, 4, 3));
        assert_eq!(wrapped.len(), 3);
        assert!(wrapped.iter().all(|t| disp_width(t) <= 4), "{wrapped:?}");
    }

    #[test]
    fn flush_renders_only_the_suffix_once() {
        let mut a = App::new();
        for i in 0..40 {
            update(&mut a, Ev::Msg(Msg::Banner(format!("row {i}"))));
        }
        let first = texts_of(&flush_lines(&a, 80, 0));
        assert_eq!(
            first.len(),
            a.rows.len(),
            "from 0 renders every row exactly once"
        );
        let delta = texts_of(&flush_lines(&a, 80, a.rows.len() - 2));
        assert_eq!(delta.len(), 2, "only unflushed rows render: {delta:?}");
        assert!(delta.iter().any(|t| t == "row 39"));
    }

    #[test]
    fn draft_prompt_uses_the_inset_and_never_enters_submitted_text_or_history() {
        let mut a = App::new();
        assert_eq!(disp_width(PROMPT), INDENT);
        type_str(&mut a, "> 精卫");
        let draft = pane(&a, 18, 10);
        assert_eq!(
            update(&mut a, key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::Submit("> 精卫".into())
        );
        assert_eq!(a.input.text, "> 精卫");
        super::super::input::accepted(&mut a, "> 精卫".into());
        assert_eq!(a.input.history, ["> 精卫"]);
        a.rows.push(Row::UserMessage(a.input.history[0].clone()));
        let history = flush_lines(&a, 18, 0);
        assert_eq!(draft.lines[1].to_string(), "❯ > 精卫");
        let pad = usize::from(theme().user.bg.is_some());
        assert_eq!(history[pad].to_string(), "❯ > 精卫");
        assert_eq!(draft.cursor.unwrap().col, 8);
        let narrow = flush_lines(&a, 6, 0);
        assert_eq!(texts_of(&narrow[pad..pad + 2]), ["❯ > 精", "  卫"]);
    }

    #[test]
    fn user_background_pads_the_whole_message_once_like_the_draft() {
        use ratatui::{buffer::Buffer, layout::Rect, text::Text, widgets::Widget};
        for light in [false, true] {
            let t = Theme::new(true, light);
            let mut lines = Vec::new();
            user_message("精卫填海中\n第二行", 12, t.user, &mut lines);
            assert_eq!(
                texts_of(&lines),
                [" ", "❯ 精卫填海", "  中", "  第二行", " "]
            );
            lines.extend([
                composer_edge(12, &t),
                draft_line(String::new(), 12, true, &t),
                composer_edge(12, &t),
            ]);
            let area = Rect::new(0, 0, 12, 8);
            let mut buffer = Buffer::empty(area);
            Text::from(lines).render(area, &mut buffer);
            assert_eq!(buffer[(0, 6)].symbol(), "❯");
            assert_eq!(buffer[(0, 6)].fg, t.prompt.fg.unwrap());
            assert_eq!(buffer[(0, 1)].symbol(), "❯");
            for y in [0, 4] {
                assert_eq!(buffer[(0, y)].symbol(), " ");
            }
            for y in 0..area.height {
                for x in [0, 2, 10, 11] {
                    assert_eq!(buffer[(x, y)].bg, t.user.bg.unwrap(), "{x}, {y}");
                }
            }
        }
    }

    #[test]
    fn a_resize_reflows_the_message_inside_the_same_padding() {
        let mut app = App::new();
        app.rows.push(Row::UserMessage("第一行第二行".into()));
        let pad = usize::from(theme().user.bg.is_some());
        for (w, count) in [(24, 1), (10, 2)] {
            let history = flush_lines(&app, w, 0);
            assert_eq!(history.len(), count + 2 * pad);
            assert_eq!(transcript_tail(&app, w, 8), history);
            assert_eq!(transcript_tail(&app, w, 1), &history[history.len() - 1..]);
        }
    }

    #[test]
    fn one_unpainted_row_separates_activity_and_the_padded_input() {
        let mut app = App::new();
        app.rows.push(Row::Line("ready".into()));
        for working in [false, true] {
            if working {
                update(&mut app, Ev::Msg(Msg::TaskBegin));
            }
            for (w, h) in [(40, 10), (80, 24)] {
                let pane = frame(&mut app, w, h);
                let input = pane.cursor.unwrap().row as usize;
                assert_eq!(input, h as usize - 3);
                assert_eq!(pane.lines[input - 1], composer_edge(w as usize, theme()));
                assert_eq!(pane.lines[input - 2], Line::default());
                let preceding = pane.lines[input - 3].to_string();
                assert!(
                    preceding.contains(if working { "Waiting" } else { "ready" }),
                    "{preceding}"
                );
            }
        }
    }
    #[test]
    fn a_short_screen_keeps_preview_text_ahead_of_optional_spacing() {
        let mut a = App::new();
        a.rows.push(Row::UserMessage("review".into()));
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        a.status.task.as_mut().unwrap().preview = "精卫".into();
        let lines = texts_of(&frame(&mut a, 40, 6).lines);
        assert_eq!(lines[0], "• 精卫");
        assert!(lines[1].contains("Waiting"));
    }

    #[test]
    fn a_new_character_only_changes_the_last_unfinished_preview_line() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        assert_eq!(activity(&a, 20, 24).len(), 1);
        a.status.task.as_mut().unwrap().preview = "abcdefghijklmnopqrstuvwxyz".repeat(6);
        let before = texts_of(&frame(&mut a, 20, 24).lines);
        a.status.task.as_mut().unwrap().preview.push('!');
        let after = texts_of(&frame(&mut a, 20, 24).lines);
        let changes = before
            .iter()
            .zip(&after)
            .filter(|(a, b)| a != b)
            .collect::<Vec<_>>();
        assert_eq!(changes.len(), 1);
        assert!(changes[0].1.ends_with('!'));
    }
    #[test]
    fn pane_frames_input_with_padding_or_rules_and_anchors_the_bar() {
        let mut a = App::new();
        let p = pane(&a, 80, 24);
        let texts = texts_of(&p.lines);
        assert_eq!(texts.len(), 4, "rule, input, rule, bar: {texts:?}");
        let frame = if theme().input.bg.is_some() {
            " ".into()
        } else {
            "─".repeat(80)
        };
        assert_eq!(texts[0], frame);
        assert_eq!(texts[1], "❯ ");
        assert_eq!(texts[2], frame);
        for row in &p.lines[..3] {
            assert_eq!(row.style.bg, theme().input.bg);
        }
        assert_eq!(p.lines[3].style.bg, None);
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 1,
                col: INDENT as u16
            })
        );

        update(&mut a, Ev::Msg(Msg::TaskBegin));
        let p = pane(&a, 80, 24);
        assert_eq!(
            p.cursor.map(|c| c.row as usize),
            Some(texts_of(&p.lines).len() - 3),
            "the input row stays editable while a task runs"
        );
        assert!(!texts_of(&p.lines).iter().any(|t| t.contains("busy")));
    }
    #[test]
    fn menu_hangs_above_the_top_rule_and_leaves_the_frame_in_place() {
        // The slash-command menu grows the pane upward, not between the
        // rules — so the frame around the input (top rule + input row +
        // bottom rule + bar) sits at the same rows whether the menu is
        // up or not. What was "the input row pushed open by the menu" is
        // now "the menu just added rows above the top rule".
        let mut a = App::new();
        type_str(&mut a, "/");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_completion_candidates(),
        );
        let open = texts_of(&pane(&a, 80, 24).lines);
        // p.lines = [...menu rows..., top_rule, input, bottom_rule, bar]
        let input_row_open = open.len() - 3;
        let top_rule_open = open.len() - 4;
        let menu_rows_open = top_rule_open - 1;
        assert_eq!(open[menu_rows_open], "");
        assert!(
            menu_rows_open >= 1,
            "at least one menu row is showing: {open:?}"
        );
        // the rows above the top rule are menu rows — the first carries the
        // highlight glyph, the rest the dimmed gutter
        assert!(
            open[0].starts_with("▸ "),
            "the first menu row is the highlighted one: {open:?}"
        );
        for t in &open[1..menu_rows_open] {
            assert!(
                t.starts_with("  "),
                "non-selected menu rows carry the dim gutter: {t:?}"
            );
            assert!(
                !t.starts_with("─────"),
                "the top rule only follows the menu: {t:?}"
            );
        }
        assert_eq!(open[top_rule_open], composer_edge(80, theme()).to_string());
        assert_eq!(open[input_row_open], "❯ /");
        assert_eq!(open[open.len() - 2], composer_edge(80, theme()).to_string());

        // Esc dismisses the menu — the frame is back at the bottom of the pane.
        dismiss_completion(&mut a);
        let closed = texts_of(&pane(&a, 80, 24).lines);
        assert_eq!(
            closed.len(),
            4,
            "without the menu, the pane is the bare frame: {closed:?}"
        );
        assert_eq!(
            closed[0], open[top_rule_open],
            "the top rule moved from row {top_rule_open} to row 0"
        );
        assert_eq!(
            closed[1], open[input_row_open],
            "the input row is the same content, just higher up"
        );
        assert_eq!(closed[2], composer_edge(80, theme()).to_string());
    }

    #[test]
    fn multi_line_draft_renders_one_row_per_line_with_caret() {
        let mut a = App::new();
        type_str(&mut a, "one");
        update(&mut a, key(KeyCode::Char('j'), KeyModifiers::CONTROL));
        type_str(&mut a, "tw");
        let p = pane(&a, 40, 24);
        let texts = texts_of(&p.lines);
        assert_eq!(texts[1], "❯ one");
        assert_eq!(texts[2], "  tw");
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 2,
                col: (INDENT + 2) as u16
            })
        );
    }

    #[test]
    fn input_block_windows_to_fit_the_screen_and_keeps_the_caret() {
        let mut a = App::new();
        for i in 0..30 {
            type_str(&mut a, &format!("l{i}"));
            update(&mut a, key(KeyCode::Char('j'), KeyModifiers::CONTROL));
        }
        let p = pane(&a, 40, 10);
        let texts = texts_of(&p.lines);
        let block = &texts[1..texts.len() - 2];
        assert!(block.len() < 31, "the block is capped: {block:?}");
        assert_eq!(
            block[block.len() - 2].trim(),
            "l29",
            "the tail of the draft is visible: {block:?}"
        );
        assert_eq!(
            block.last().unwrap().trim(),
            "",
            "the caret rides the trailing empty row: {block:?}"
        );
        assert_eq!(
            p.cursor.unwrap().row as usize,
            1 + block.len() - 1,
            "caret row is inside the block"
        );
        // walk the caret to the very front: the window follows it up
        a.input.cursor = 0;
        let texts = texts_of(&pane(&a, 40, 10).lines);
        let block = &texts[1..texts.len() - 2];
        assert!(
            block[0].ends_with("l0"),
            "the window slid up to the caret: {block:?}"
        );
    }

    #[test]
    fn pane_input_row_tracks_cursor_for_latins_and_cjk() {
        let mut a = App::new();
        type_str(&mut a, "精卫 fill");
        let p = pane(&a, 40, 24);
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 1,
                col: (INDENT + disp_width("精卫 fill")) as u16
            })
        );
        // walk back over a wide char: the column drops by 2
        update(&mut a, key(KeyCode::Left, KeyModifiers::NONE));
        let p = pane(&a, 40, 24);
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 1,
                col: (INDENT + disp_width("精卫 fil")) as u16
            })
        );
    }
    #[test]
    fn pane_bar_is_the_ledger() {
        let mut a = App::new();
        informed(&mut a);
        a.status.turn.input = 100;
        let texts = texts_of(&pane(&a, 80, 24).lines);
        let bar = texts.last().unwrap();
        assert!(
            bar.contains("ctx 100/1.0M"),
            "the finished request sizes the gauge: {bar}"
        );
        assert!(!bar.contains('#'), "no step counter: {bar}");
        assert!(
            !bar.contains("total"),
            "session totals are not bar material: {bar}"
        );
        assert!(bar.contains("Enter Send"));
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        update(&mut a, Ev::Tick(super::super::model::TICK));
        let after = texts_of(&pane(&a, 80, 24).lines).pop().unwrap();
        assert!(after.contains("Enter Queue") && after.contains("ctx 100/1.0M"));
    }
    #[test]
    fn flushed_lines_wrap_within_the_width() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::Banner("x".repeat(200))));
        let texts = texts_of(&flush_lines(&a, 40, 0));
        assert!(
            texts.len() >= 5,
            "a 200-column line wraps into w=40 rows: {texts:?}"
        );
        for t in &texts {
            assert!(disp_width(t) <= 40, "no chunk overflows its row: {texts:?}");
        }
        assert_eq!(
            texts.concat(),
            "x".repeat(200),
            "nothing is ellipsized away: {texts:?}"
        );
    }
    #[test]
    fn notes_render_without_background_when_color_is_off() {
        let mut a = App::new();
        update(
            &mut a,
            Ev::Msg(Msg::Note {
                sev: crate::ui::Sev::Err,
                text: "api 429".into(),
            }),
        );
        let row = flush_lines(&a, 60, 0)
            .into_iter()
            .find(|l| l.spans.iter().any(|sp| sp.content.contains("api 429")))
            .expect("error row rendered");
        assert!(
            row.spans.iter().all(|sp| sp.style.bg.is_none()),
            "NO_COLOR strips backgrounds"
        );
    }
    #[test]
    fn actions_still_flow_through() {
        let mut a = App::new();
        type_str(&mut a, "hi");
        assert!(matches!(
            update(&mut a, key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::Submit(_)
        ));
    }

    // ---- the gaps the slice asked for ---------------------------------------

    /// An empty candidate list does not make the menu vanish: it says
    /// what it found nothing for.
    #[test]
    fn an_empty_menu_says_it_has_no_matches() {
        let mut a = App::new();
        type_str(&mut a, "/zzz");
        set_completion(&mut a, CompletionKind::Command, "zzz", vec![]);
        let texts = texts_of(&pane(&a, 80, 24).lines);
        assert!(
            texts.iter().any(|t| t.contains("(no matches for /zzz)")),
            "{texts:?}"
        );
    }

    #[test]
    fn a_long_menu_keeps_the_selection_visible() {
        let mut a = App::new();
        type_str(&mut a, "/");
        let cands: Vec<CompletionItem> = (0..8)
            .map(|i| CompletionItem {
                insert: format!("c{i}"),
                label: format!("/c{i}"),
                description: "a command".into(),
                trailing_space: false,
            })
            .collect();
        set_completion(&mut a, CompletionKind::Command, "", cands);
        let texts = texts_of(&pane(&a, 80, 24).lines);
        assert_eq!(texts.len(), MENU_ROWS + 5);
        a.completion.as_mut().unwrap().selected = 7;
        for h in 5..=12 {
            let p = pane(&a, 80, h);
            assert!(p.lines.len() <= h as usize);
            assert!(texts_of(&p.lines).iter().any(|l| l.starts_with("▸ /c7")));
        }
    }

    #[test]
    fn soft_wrap_preserves_input_and_places_caret_on_last_line() {
        let mut a = App::new();
        type_str(&mut a, &"x".repeat(50));
        let p = pane(&a, 20, 24);
        assert_eq!(p.cursor, Some(Cursor { row: 4, col: 4 }));
        assert_eq!(p.lines[4].to_string(), "  xx");
        assert!(p.lines.iter().all(|l| l.width() <= 20));
        assert_eq!(a.input.text, "x".repeat(50));
    }
    /// A warning is not an error: it is not painted as one.
    #[test]
    fn a_warning_note_is_not_painted_like_an_error() {
        let mut a = App::new();
        update(
            &mut a,
            Ev::Msg(Msg::Note {
                sev: crate::ui::Sev::Warn,
                text: " watch out ".into(),
            }),
        );
        update(
            &mut a,
            Ev::Msg(Msg::Note {
                sev: crate::ui::Sev::Err,
                text: " api 429 ".into(),
            }),
        );
        let rows = flush_lines(&a, 60, 0);
        let warn = rows
            .iter()
            .find(|l| l.spans.iter().any(|s| s.content.contains("watch out")))
            .expect("the warning rendered");
        let err = rows
            .iter()
            .find(|l| l.spans.iter().any(|s| s.content.contains("api 429")))
            .expect("the error rendered");
        for (row, label, style) in [
            (err, "Error", theme().error),
            (warn, "Warning", theme().warning),
        ] {
            assert_eq!(row.spans[0].content.trim(), label);
            assert_eq!(row.spans[0].style, style);
            assert_eq!(row.spans.last().unwrap().style, theme().text);
        }
    }

    #[test]
    fn multi_line_task_keeps_its_left_inset() {
        let mut a = App::new();
        a.rows.push(Row::UserMessage("first\nsecond".into()));
        let lines = flush_lines(&a, 40, 0);
        let pad = usize::from(theme().user.bg.is_some());
        assert_eq!(texts_of(&lines[pad..pad + 2]), ["❯ first", "  second"]);
    }

    #[test]
    fn tiny_windows_reserve_the_last_row_and_never_place_a_cursor_outside() {
        let mut a = App::new();
        informed(&mut a);
        type_str(&mut a, "精卫");
        for _ in 0..12 {
            update(&mut a, key(KeyCode::Char('j'), KeyModifiers::CONTROL));
        }
        for working in [false, true] {
            if working {
                update(&mut a, Ev::Msg(Msg::TaskBegin));
            }
            for h in 1..=13 {
                for w in [1, 2, 3, 4, 8, 20, 80] {
                    let p = pane(&a, w, h);
                    assert!((1..=h as usize).contains(&p.lines.len()));
                    if h > 1 {
                        assert_eq!(p.lines.last(), Some(&footer(&a, w as usize)))
                    }
                    if let Some(c) = p.cursor {
                        assert!(c.row < h && c.col < w)
                    }
                }
            }
        }
    }
}
