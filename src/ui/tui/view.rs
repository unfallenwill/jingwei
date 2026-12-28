//! Conversation rows flush once. Only the bounded preview and activity
//! area are repainted while the model or tools are running.
use super::{
    conversation::{clean, text},
    model::{App, Completion, Row},
};
use super::{markdown, theme::*};
use crate::ui::{disp_width, elapsed_str, truncate_cols, wrap_cols, Usage};

use ratatui::text::{Line, Span};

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

/// Drop the leftmost segment first. The context gauge survives longest.
pub fn bar_text(app: &App, max_w: usize) -> String {
    let i = &app.info;
    let mut parts = Vec::new();
    if !i.model.is_empty() {
        parts.push(i.model.replace(char::is_control, " "))
    }
    if !i.effort.is_empty() {
        parts.push(i.effort.into())
    }
    if let Some(p) = cache_pct(&app.status.total) {
        parts.push(format!("cache {p:.2}%"))
    }
    if i.context_limit > 0 && app.status.turn.context_in() > 0 {
        parts.push(format!(
            "ctx {}/{}",
            humanize(app.status.turn.context_in()),
            humanize(i.context_limit)
        ))
    }
    for index in 0..parts.len() {
        let text = parts[index..].join(SEPARATOR);
        let width = disp_width(&text);
        if width <= max_w {
            return format!("{}{text}", " ".repeat(max_w - width));
        }
    }
    String::new()
}

/// The inline pane: the only part of the primary screen jingwei draws.
///
/// ```text
/// (streaming tail — only while a line is in flight)
/// ───────────────────────────── rule
/// ❯ the input, one row per line while composing
/// ───────────────────────────── rule
/// the ledger bar, flush right
/// ```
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

/// One dim separator rule spanning the width — the pane's frame.
fn rule(w: usize) -> Line<'static> {
    Line::from(Span::styled(RULE.repeat(w), THEME.subtle))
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

fn activity(app: &App, w: usize, h: usize) -> Vec<Line<'static>> {
    let mut lines = vec![];
    let Some(task) = &app.status.task else {
        return lines;
    };
    let room = h.saturating_sub(4).min(PREVIEW_LINES + 2);
    if room == 0 {
        return lines;
    }
    let cap = room.saturating_sub(2);
    if cap > 0 {
        let comment;
        let body = if task.preview.is_empty() {
            comment = task
                .comment
                .map(|i| text(&app.trace.entries[i]))
                .unwrap_or_default();
            &comment
        } else {
            &task.preview
        };
        let mut parts = vec![];
        for line in body.rsplit('\n') {
            let suffix = tail(&clean(line), w * (cap + 1));
            parts.extend(wrap_cols(&suffix, w).into_iter().rev().take(cap + 1));
            if parts.len() > cap {
                break;
            }
        }
        let more = parts.len() > cap;
        parts.truncate(cap);
        parts.reverse();
        if more {
            parts[0] = truncate_cols(&format!("… {}", parts[0]), w)
        }
        lines.resize(cap - parts.len(), Line::default());
        lines.extend(parts.into_iter().map(Line::from));
    }
    let phase = if app.cancel_sent {
        "Cancelling"
    } else {
        &task.phase
    };
    let phase = phase.replace(char::is_control, " ");
    let duration = format!(" · {}", elapsed_str(task.elapsed));
    let space = w.saturating_sub(if w >= disp_width(&duration) + 4 {
        disp_width(&duration) + 2
    } else {
        2
    });
    let label = if let Some((action, path)) = phase.split_once(' ') {
        let rest = space.saturating_sub(disp_width(action) + 1);
        format!("{action} {}", tail(path, rest))
    } else {
        phase
    };
    let mut activity = vec![Span::styled(format!("{ACTIVITY} "), THEME.active)];
    let label = fit(&label, space);
    let (verb, target) = label.split_at(label.find(' ').unwrap_or(label.len()));
    activity.push(Span::styled(verb.to_owned(), THEME.strong));
    activity.push(Span::raw(target.to_owned()));
    if w >= disp_width(&duration) + 4 {
        activity.push(Span::styled(duration, THEME.muted));
    }
    lines.push(Line::from(activity));
    if room > 1 {
        if let Some(first) = task.queued.front() {
            let more = task.queued.len() - 1;
            let suffix = if more > 0 {
                format!(" (+{more})")
            } else {
                String::new()
            };
            let label = format!("⏳ queued · {}", first.replace(char::is_control, " "));
            let preview = fit(&label, w.saturating_sub(suffix.len()));
            lines.push(Line::styled(
                fit(&format!("{preview}{suffix}"), w),
                THEME.active,
            ))
        } else {
            lines.push(Line::styled(
                truncate_cols(&app.summary.stats(true), w),
                THEME.muted,
            ))
        }
    }
    lines
}

pub fn pane(app: &App, w: u16, h: u16) -> Pane {
    let w = w.max(1) as usize;
    let h = h.max(1) as usize;
    let mut lines = activity(app, w, h);
    if h > 4 {
        if let Some(c) = &app.completion {
            lines.extend(menu_rows(c, w, (h - 4).min(MENU_ROWS)))
        }
    }
    if h >= 4 {
        lines.push(rule(w));
    }
    let cap = h.saturating_sub(lines.len() + 2).max(1);
    let (rows, caret_row, caret_col) = input_rows(app, w, cap);
    let cursor = Some(Cursor {
        row: (lines.len() + caret_row) as u16,
        col: caret_col.min(w - 1) as u16,
    });
    lines.extend(rows);

    if h >= 3 {
        lines.push(rule(w));
    }
    if h >= 2 {
        lines.push(status_row(app, w));
    }
    Pane { lines, cursor }
}

fn menu_rows(c: &Completion, w: usize, limit: usize) -> Vec<Line<'static>> {
    if c.candidates.is_empty() {
        return vec![Line::styled(
            fit(&format!("  (no matches for /{})", c.prefix), w),
            THEME.muted,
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
                Span::styled(if selected { SELECTED } else { "  " }, THEME.accent),
                Span::styled(label, if selected { THEME.strong } else { THEME.text }),
            ];
            if !item.description.is_empty() && room > 0 {
                spans.push(Span::styled(
                    format!("  {}", fit(&item.description, room)),
                    THEME.muted,
                ));
            }
            Line::from(spans)
        })
        .collect()
}

fn prompt(first: bool, w: usize) -> Span<'static> {
    if w <= prompt_w() {
        Span::raw("")
    } else if first {
        Span::styled(PROMPT, THEME.accent)
    } else {
        Span::raw(" ".repeat(prompt_w()))
    }
}

/// The input block: one row per line of the draft (prompt gutter only
/// on the first), horizontally scrolled on the caret's row, vertically
/// windowed to `cap` rows. Returns the rows, caret row, and column.
fn input_rows(app: &App, w: usize, cap: usize) -> (Vec<Line<'static>>, usize, usize) {
    let text = &app.input.text;
    let i = app.input.caret();
    let lines: Vec<&str> = text.split('\n').collect();
    let line_idx = text[..i].matches('\n').count();
    let line_start = text[..i].rfind('\n').map(|p| p + 1).unwrap_or(0);
    let off = i - line_start; // byte offset of the caret within its line

    // the vertical window: the last `cap` rows, slid up to keep the caret
    let start = if lines.len() <= cap {
        0
    } else {
        (lines.len() - cap).min(line_idx)
    };

    let gutter_w = if w > prompt_w() { prompt_w() } else { 0 };
    let avail = w - gutter_w;
    let mut rows = vec![];
    let mut caret_row = 0;
    let mut caret_col = prompt_w();
    for (j, l) in lines.iter().enumerate().skip(start).take(cap) {
        let gutter = prompt(j == 0, w);
        if j == line_idx {
            let (shown, col) = line_window(l, off, avail);
            caret_row = j - start;
            caret_col = gutter_w + col;
            rows.push(Line::from(vec![gutter, Span::raw(shown)]));
        } else {
            rows.push(Line::from(vec![gutter, Span::raw(truncate_cols(l, avail))]));
        }
    }
    (rows, caret_row, caret_col)
}

/// The caret's row, horizontally windowed: when the text before the caret
/// is wider than the row, drop whole graphemes from the front so the caret
/// stays visible. Returns the shown text and the caret's column within it.
fn line_window(line: &str, off: usize, avail: usize) -> (String, usize) {
    use unicode_segmentation::UnicodeSegmentation;
    let before = &line[..off.min(line.len())];
    if disp_width(before) <= avail.saturating_sub(1) {
        let col = disp_width(before);
        return (fit(line, avail), col);
    }
    let mut start = off;
    let mut width = 0;
    for (s, g) in line[..off].grapheme_indices(true).rev() {
        let gw = disp_width(g).max(1);
        if width + gw > avail.saturating_sub(4) {
            break;
        }
        width += gw;
        start = s;
    }
    (
        format!(
            "…{}",
            truncate_cols(&line[start..], avail.saturating_sub(1))
        ),
        width + 1,
    )
}

pub fn flush_lines(app: &App, w: usize, from: usize) -> Vec<Line<'static>> {
    let mut out = vec![];
    for row in &app.rows[from.min(app.rows.len())..] {
        row_lines(row, w, &mut out);
    }
    out
}

/// The last `n` rendered transcript lines at width `w` — the visible
/// tail a resize redraw reprints. Only committed rows: the live block
/// (streaming text, the thinking tail) is the pane's, and must not be
/// doubled here.
#[cfg(test)]
fn transcript_tail(app: &App, w: usize, n: usize) -> Vec<Line<'static>> {
    tail_before(app, w, n, app.rows.len())
}

pub(super) fn tail_before(app: &App, w: usize, n: usize, end: usize) -> Vec<Line<'static>> {
    let mut tail = Vec::new();
    for row in app.rows[..end].iter().rev() {
        if tail.len() == n {
            break;
        }
        let mut lines = vec![];
        row_lines(row, w, &mut lines);
        tail.extend(lines.into_iter().rev().take(n - tail.len()));
    }
    tail.reverse();
    tail
}

fn row_lines(row: &Row, w: usize, out: &mut Vec<Line<'static>>) {
    match row {
        Row::UserMessage(t) => {
            let avail = if w > prompt_w() + 1 {
                w - prompt_w()
            } else {
                w
            };
            for (j, l) in clean(t).split('\n').enumerate() {
                for (k, chunk) in wrap_cols(l, avail).into_iter().enumerate() {
                    let gutter = prompt(j == 0 && k == 0, w.saturating_sub(1));
                    out.push(Line::from(vec![gutter, Span::raw(chunk)]))
                }
            }
        }
        Row::Sep => out.push(Line::default()),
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
                THEME.warning
            } else if kind == "↺" {
                THEME.muted
            } else {
                THEME.strong
            };
            out.push(Line::from(vec![
                Span::styled(format!("{kind}  "), mark),
                Span::raw(path),
                Span::styled(format!("{gap} {note}"), THEME.muted),
            ]))
        }
        Row::Note(sev, t) => {
            let (label, style) = match sev {
                crate::ui::Sev::Err => ("Error  ", THEME.error),
                crate::ui::Sev::Warn => ("Warning  ", THEME.warning),
            };
            let mut first = true;
            let prefix = if w > label.len() + 1 {
                label.len()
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
                    out.push(Line::from(vec![Span::styled(head, style), Span::raw(text)]));
                    first = false;
                }
            }
        }
        Row::Markdown(t) => markdown::render(&text(t), w, &THEME, out),
        Row::Line(t) | Row::Summary(t) => {
            let style = if matches!(row, Row::Summary(_)) {
                THEME.muted
            } else {
                THEME.text
            };
            for l in clean(t).split('\n') {
                out.extend(
                    wrap_cols(l, w)
                        .into_iter()
                        .map(|s| Line::from(Span::styled(s, style))),
                )
            }
        }
    }
}

/// The status bar row: [`bar_text`]'s ledger, dim, truncated to one
/// physical row. Empty string when there is nothing to say.
fn status_row(app: &App, w: usize) -> Line<'static> {
    let bar = bar_text(app, w);
    if bar.is_empty() {
        Line::from("")
    } else {
        Line::from(Span::styled(bar, THEME.muted))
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
    fn bar_segments_appear_as_data_arrives() {
        // nothing known, nothing happening: the bar says nothing
        assert_eq!(bar_text(&App::new(), BAR_W), "");
        // identity arrives with the frontend's facts — the ledger flushes
        // right, and with no traffic yet it is all there is to say
        let mut a = App::new();
        informed(&mut a);
        assert_eq!(
            bar_text(&a, BAR_W),
            format!("{}test-model", " ".repeat(BAR_W - disp_width("test-model")))
        );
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

        // wide: everything, flush right
        let wide = bar_text(&a, 120);
        assert!(
            wide.contains("test-model")
                && wide.contains("cache 30.77%")
                && wide.contains("ctx 45.0k/1.0M"),
            "{wide}"
        );
        assert!(wide.starts_with(' '), "flush right: {wide}");

        // narrower: identity sheds first — the banner already said it
        let mid = bar_text(&a, 38);
        assert!(!mid.contains("test-model"), "model shed: {mid}");
        assert!(
            mid.contains("cache 30.77%") && mid.contains("ctx 45.0k/1.0M"),
            "{mid}"
        );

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
            assert!(
                disp_width(&truncate_cols(&bar_text(&a, w), w)) <= w,
                "w={w}"
            );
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
    fn pane_is_framed_by_rules_tail_input_bar() {
        let mut a = App::new();
        let p = pane(&a, 80, 24);
        let texts = texts_of(&p.lines);
        assert_eq!(texts.len(), 4, "rule, input, rule, bar: {texts:?}");
        assert!(texts[0].starts_with("─────"), "top rule: {texts:?}");
        assert!(texts[1].starts_with("❯ "), "input row carries the prompt");
        assert!(texts[2].starts_with("─────"), "bottom rule: {texts:?}");
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 1,
                col: prompt_w() as u16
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
        let menu_rows_open = top_rule_open;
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
        assert!(
            open[top_rule_open].starts_with("─────"),
            "the top rule still frames the input: {open:?}"
        );
        assert!(
            open[input_row_open].starts_with('❯'),
            "the input row carries the prompt under the rule: {open:?}"
        );
        assert!(
            open[open.len() - 2].starts_with("─────"),
            "the bottom rule stays one row above the bar: {open:?}"
        );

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
        assert!(closed[2].starts_with("─────"), "bottom rule: {closed:?}");
    }

    #[test]
    fn multi_line_draft_renders_one_row_per_line_with_caret() {
        let mut a = App::new();
        type_str(&mut a, "one");
        update(&mut a, key(KeyCode::Char('j'), KeyModifiers::CONTROL));
        type_str(&mut a, "tw");
        let p = pane(&a, 40, 24);
        let texts = texts_of(&p.lines);
        assert_eq!(
            texts[1], "❯ one",
            "first line carries the prompt: {texts:?}"
        );
        assert_eq!(
            texts[2],
            format!("{}tw", " ".repeat(prompt_w())),
            "continuation aligns under the prompt"
        );
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 2,
                col: (prompt_w() + 2) as u16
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
                col: (prompt_w() + disp_width("精卫 fill")) as u16
            })
        );
        // walk back over a wide char: the column drops by 2
        update(&mut a, key(KeyCode::Left, KeyModifiers::NONE));
        let p = pane(&a, 40, 24);
        assert_eq!(
            p.cursor,
            Some(Cursor {
                row: 1,
                col: (prompt_w() + disp_width("精卫 fil")) as u16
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
        // the bar ignores task state entirely: working changes nothing it says
        let before = bar.clone();
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        update(&mut a, Ev::Tick(super::super::model::TICK));
        let after = texts_of(&pane(&a, 80, 24).lines).pop().unwrap();
        assert_eq!(after, before, "a running task leaves the ledger alone");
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
        assert_eq!(texts.len(), MENU_ROWS + 4);
        a.completion.as_mut().unwrap().selected = 7;
        for h in 5..=12 {
            let p = pane(&a, 80, h);
            assert!(p.lines.len() <= h as usize);
            assert!(texts_of(&p.lines).iter().any(|l| l.starts_with("▸ /c7")));
        }
    }

    /// A line wider than the row scrolls under the caret: the front is
    /// dropped and the caret stays visible.
    #[test]
    fn a_long_line_scrolls_horizontally_to_keep_the_caret_visible() {
        let mut a = App::new();
        type_str(&mut a, &"x".repeat(50));
        let p = pane(&a, 20, 24);
        let texts = texts_of(&p.lines);
        assert!(
            texts[1].starts_with("❯ …"),
            "the front of the line is dropped: {texts:?}"
        );
        assert!(disp_width(&texts[1]) <= 20, "the row still fits: {texts:?}");
        assert_eq!(
            p.cursor.unwrap().col,
            (prompt_w() + 15) as u16,
            "the caret rides the window"
        );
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
            (err, "Error", THEME.error),
            (warn, "Warning", THEME.warning),
        ] {
            assert_eq!(row.spans[0].content.trim(), label);
            assert_eq!(row.spans[0].style, style);
            assert_eq!(row.spans.last().unwrap().style, THEME.text);
        }
    }

    /// A multi-line task echoes as one row per line, the continuation
    /// lines lining up under the prompt.
    #[test]
    fn a_continuation_line_lines_up_under_the_prompt() {
        let mut a = App::new();
        a.rows.push(Row::UserMessage("first\nsecond".into()));
        let texts = texts_of(&flush_lines(&a, 40, 0));
        assert_eq!(texts.len(), 2, "one row per line of the task: {texts:?}");
        assert!(
            texts[0].starts_with("❯ "),
            "the first line carries the prompt: {texts:?}"
        );
        assert_eq!(
            texts[1],
            format!("{}second", " ".repeat(prompt_w())),
            "the continuation aligns: {texts:?}"
        );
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
                        assert_eq!(p.lines.last(), Some(&status_row(&a, w as usize)))
                    }
                    if let Some(c) = p.cursor {
                        assert!(c.row < h && c.col < w)
                    }
                }
            }
        }
    }
}
