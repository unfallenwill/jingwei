//! TUI view: pure functions of the state. The REPL owns only a small pane at
//! the bottom of the *primary* screen — [`pane`] renders it. The transcript
//! is not a screen the app scrolls: finished rows are rendered once by
//! [`flush_lines`] and appended above the pane into the terminal's own
//! scrollback, where the wheel (and everything that was on screen before
//! jingwei started) already works. [`browse`] renders the Ctrl-O overlay:
//! the one full-screen view, on the alternate screen, that may scroll.
//!
//! Views never touch a terminal, a clock, or a random number; tests assert
//! on the produced rows directly. Layout is three-faced by design ([`Lay`]):
//! what is flushed into the scrollback wraps at the width it was flushed
//! with and is then immutable — the wrap is baked, exactly like a shell's
//! own output (a later resize cannot re-wrap it, only the next flush can) —
//! the review overlay re-renders every frame and re-wraps at the live
//! width, and the pane's live rows truncate to one physical row each,
//! because they are previews, not record: a row that rewrites itself every
//! frame owes the pane a predictable shape, not the whole line.
//!
//! Styling honors [`crate::ui::color_on`]: with NO_COLOR the same
//! structure renders without color, exactly like the plain frontend.

use super::model::{App, Completion, Fold, Mode, Row, THINK_TAIL_SHOWN};
use crate::ui::{
    color_on, disp_width, elapsed_str, prompt_w, thought_folded, truncate_cols, wrap_cols, Usage,
    ERR_BG, FOLD_GUTTER, PROMPT_GUTTER, PROMPT_HEAD, WARN_BG,
};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// How many body lines a *collapsed* tool tail shows before the "+N" marker.
/// Small on purpose: the folded REPL shows a preview, Ctrl-O (or the plain
/// log's 20-line echo) exists to see the rest.
pub const TOOL_TAIL_SHOWN: usize = 3;

// ---- the status bar's text (moved out of main.rs: view vocabulary, all of it)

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

/// The status bar's text within `max_w` display columns: the session's
/// ledger, flush right, pure — so tests pin it directly.
///
/// The ledger answers "who am I talking to, how much room is left":
/// model first (the banner already said it), then cache
/// rate, then the ctx gauge — with the browse hint pinned. When
/// nothing unpinned is left to shed, the bar truncates, keeping its
/// one-physical-row law.
pub fn bar_text(app: &App, max_w: usize) -> String {
    let mut segs = bar_segs(app);
    loop {
        let r = segs
            .iter()
            .map(|s| s.content.clone())
            .collect::<Vec<_>>()
            .join(" · ");
        if r.is_empty() {
            return String::new();
        }
        let rw = disp_width(&r);
        if rw <= max_w || segs.iter().all(|s| s.pinned) {
            // flush right: where the ledger has always sat
            return if rw >= max_w {
                truncate_cols(&r, max_w)
            } else {
                format!("{}{r}", " ".repeat(max_w - rw))
            };
        }
        let i = segs
            .iter()
            .position(|s| !s.pinned)
            .expect("an unpinned segment exists");
        segs.remove(i);
    }
}

/// One ledger segment: its text, and whether it may be shed when the pane
/// narrows. Pinned: the browse hint.
struct Seg {
    content: String,
    pinned: bool,
}

/// The bar's segments (see [`bar_text`]). They appear as their data
/// arrives: no cache traffic — no cache rate; no read yet — no ctx
/// gauge; unknown limits — no ctx gauge either.
fn bar_segs(app: &App) -> Vec<Seg> {
    let st = &app.status;
    let i = &app.info;
    let mut right = vec![];
    if !i.model.is_empty() {
        right.push(Seg {
            content: i.model.clone(),
            pinned: false,
        });
    }
    if !i.effort.is_empty() {
        right.push(Seg {
            content: i.effort.into(),
            pinned: false,
        });
    }
    if let Some(p) = cache_pct(&st.total) {
        right.push(Seg {
            content: format!("cache {p:.2}%"),
            pinned: false,
        });
    }
    if i.context_limit > 0 && st.turn.context_in() > 0 {
        right.push(Seg {
            content: format!(
                "ctx {}/{}",
                humanize(st.turn.context_in()),
                humanize(i.context_limit)
            ),
            pinned: false,
        });
    }
    if app.mode == Mode::Browse {
        right.push(Seg {
            content: "browse: ↑↓ PgUp/PgDn g/G · Ctrl-O returns".into(),
            pinned: true,
        });
    }
    right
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
    /// The terminal cursor: row within the pane (0-based) and column, on
    /// the input row the caret sits on; `None` while a task runs.
    pub cursor: Option<Cursor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cursor {
    pub row: u16,
    pub col: u16,
}

/// The Ctrl-O overlay: a full-screen unfolded review of the whole session.
#[derive(Debug)]
pub struct Screen {
    pub lines: Vec<Line<'static>>,
}

impl Screen {
    /// The plain text of each row, for assertions.
    #[cfg(test)]
    pub fn texts(&self) -> Vec<String> {
        self.lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.clone())
                    .collect::<String>()
            })
            .collect()
    }
}

/// One dim separator rule spanning the width — the pane's frame.
fn rule(w: usize) -> Line<'static> {
    Line::from(Span::styled("─".repeat(w), dim()))
}

/// Render the pane `w` columns wide inside a screen `h` rows tall (the
/// input block is capped to what fits). Row count varies with the state:
/// the tail row appears while text streams, the input block grows one
/// row per line being composed — and within a task the count only ever
/// grows. Blank padding holds the pane at its high-water mark
/// ([`Status::pane_floor`](super::model::Status::pane_floor)), so the
/// bar keeps its row while folds swap tail rows for reserve. The reserve
/// is blank: only a live, streaming block is ever drawn above the input.
pub fn pane(app: &App, w: u16, h: u16) -> Pane {
    let w = w.max(8) as usize;
    let mut lines: Vec<Line<'static>> = vec![];
    think_tail(app, w, Lay::Pane, &mut lines);
    if !app.partial.is_empty() {
        lines.push(Line::from(truncate_cols(&app.partial, w)));
    }
    for _ in lines.len()..app.status.pane_floor {
        lines.push(Line::from(""));
    }
    // The slash-command menu hangs above the top rule — between the
    // live area (think tail, partial, padding) and the input frame.
    // The input row stays at its row; the menu just overlays the rows
    // above the frame, so the frame around the input never grows.
    if let Some(c) = &app.completion {
        lines.extend(menu_rows(c, w));
    }
    lines.push(rule(w));

    let cursor = match &app.status.task {
        // while a task runs, one locked row shows the task; no caret
        Some(t) => {
            let mut text = t.text.as_str();
            let more = t.text.contains('\n');
            if more {
                text = t.text.split('\n').next().unwrap_or("");
            }
            let shown = truncate_cols(text, w.saturating_sub(prompt_w()));
            let label = if more {
                format!("{shown} …")
            } else {
                shown.to_string()
            };
            lines.push(prompt_line(&label, dim()));
            None
        }
        None => {
            // leave room for tail + two rules + the bar + the menu
            let cap = (h as usize).saturating_sub(lines.len() + 2).max(1);
            let (rows, caret_row, caret_col) = input_rows(app, w, cap);
            let caret_row = lines.len() + caret_row;
            lines.extend(rows);
            Some(Cursor {
                row: caret_row as u16,
                col: caret_col as u16,
            })
        }
    };

    lines.push(rule(w));
    lines.push(status_row(app, w));
    Pane { lines, cursor }
}

/// Render the slash-command menu as up to [`MENU_ROWS`] rows of
/// `label · description`, with the highlighted row painted bold. An
/// empty candidate list yields one placeholder row ("no matches"),
/// so the menu does not silently vanish on a typo.
fn menu_rows(c: &Completion, w: usize) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = vec![];
    if c.candidates.is_empty() {
        let row = Line::from(Span::styled(
            truncate_cols(&format!("  (no matches for /{})", c.prefix), w),
            dim(),
        ));
        out.push(row);
        return out;
    }
    for (i, item) in c.candidates.iter().take(MENU_ROWS).enumerate() {
        let is_sel = i == c.selected;
        let style = if is_sel { head_style() } else { dim() };
        // gutter for the highlight glyph; the label itself is what Tab inserts.
        let mut spans: Vec<Span<'static>> = vec![
            Span::styled(if is_sel { "▸ " } else { "  " }, style),
            Span::styled(truncate_cols(&item.label, (w / 2).max(16)), style),
        ];
        // separator + description, in dim
        spans.push(Span::styled(
            format!(
                " · {}",
                truncate_cols(&item.description, w.saturating_sub(w / 2 + 4))
            ),
            dim(),
        ));
        out.push(Line::from(spans));
    }
    let extra = c.candidates.len().saturating_sub(MENU_ROWS);
    if extra > 0 {
        out.push(Line::from(Span::styled(
            format!("  … +{extra} more"),
            dim(),
        )));
    }
    out
}

/// The most menu rows we render before falling back to "+N more".
/// Small on purpose: the menu is a hint, not the transcript.
const MENU_ROWS: usize = 6;

/// The prompt row: `❯ <label>`, continuation rows indented to match.
fn prompt_line(label: &str, style: Style) -> Line<'static> {
    Line::from(vec![
        Span::styled(PROMPT_HEAD, prompt_style()),
        Span::styled(PROMPT_GUTTER, gutter_style()),
        Span::styled(label.to_string(), style),
    ])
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

    let avail = w.saturating_sub(prompt_w());
    let mut rows = vec![];
    let mut caret_row = 0;
    let mut caret_col = prompt_w();
    for (j, l) in lines.iter().enumerate().skip(start).take(cap) {
        let head = if j == 0 {
            Span::styled(PROMPT_HEAD, prompt_style())
        } else {
            Span::raw(" ".repeat(prompt_w()))
        };
        let gutter = if j == 0 {
            Span::styled(PROMPT_GUTTER, gutter_style())
        } else {
            Span::raw("")
        };
        if j == line_idx {
            let (shown, col) = line_window(l, off, avail);
            caret_row = j - start;
            caret_col = prompt_w() + col;
            rows.push(Line::from(vec![head, gutter, Span::raw(shown)]));
        } else {
            rows.push(Line::from(vec![
                head,
                gutter,
                Span::raw(truncate_cols(l, avail)),
            ]));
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
        return (truncate_cols(line, avail), col);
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

/// How a row may lay out its text — three modes, one fact. The pane's
/// live rows truncate (rewritten every frame; previews keep the pane's
/// geometry predictable); the transcript wraps at the flush width and
/// is then baked (the scrollback is immutable, so it carries the whole
/// line at *that* width, the way a shell's own output is); the review
/// overlay wraps at the live width, re-wrapping on resize. One enum
/// because the three modes are one fact with three faces.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lay {
    /// Truncate with an ellipsis: the pane's live preview rows, one
    /// physical row each, rewritten freely.
    Pane,
    /// Wrap, baked at the flush-time width: what is printed once and never
    /// rewritten.
    Flush,
    /// Wrap, re-rendered every frame at the live width.
    Review,
}

/// Render transcript rows `from..` as they should land in the scrollback:
/// wrapped at this width — the wrap is baked once, the way a shell's own
/// output is. The caller only ever advances `from` past rows already
/// flushed, so each row is rendered exactly once, with the fold state it
/// has right now — what the ratchet has opened by then prints open, later
/// folds print as markers.
pub fn flush_lines(app: &App, w: usize, from: usize) -> Vec<Line<'static>> {
    let mut out = vec![];
    for row in &app.rows[from.min(app.rows.len())..] {
        row_lines(row, w, &mut out, Lay::Flush);
    }
    out
}

/// The last `n` rendered transcript lines at width `w` — the visible
/// tail a resize redraw reprints. Only committed rows: the live block
/// (streaming text, the thinking tail) is the pane's, and must not be
/// doubled here.
pub fn transcript_tail(app: &App, w: usize, n: usize) -> Vec<Line<'static>> {
    let mut out = vec![];
    for row in &app.rows {
        row_lines(row, w, &mut out, Lay::Flush);
    }
    if out.len() > n {
        out.split_off(out.len() - n)
    } else {
        out
    }
}

/// Render the Ctrl-O overlay `w`×`h`: every fold open, the window over the
/// rendered rows offset by the scroll position, the hint bar at the bottom.
pub fn browse(app: &App, w: u16, h: u16) -> Screen {
    let w = w.max(8) as usize;
    let body = render_rows(app, w);
    let area_h = (h as usize).saturating_sub(1);

    // The visible window: the last `area_h` rendered rows, offset by the
    // scroll position (rows scrolled up from the bottom). `Scroll::TOP`
    // means "top" — clamped against the actual content.
    let scroll = app.scroll.offset().min(body.len().saturating_sub(area_h));
    let end = body.len() - scroll;
    let start = end.saturating_sub(area_h);
    let mut lines: Vec<Line<'static>> = body[start..end].to_vec();
    while lines.len() < area_h {
        lines.push(Line::from(""));
    }
    lines.push(status_row(app, w));
    Screen { lines }
}

/// Flatten the transcript rows into rendered lines, expanding open folds.
/// One transcript row may render as several lines (a fold's body); the
/// scroll offset counts *rendered* lines, so what you see is what scrolls.
fn render_rows(app: &App, w: usize) -> Vec<Line<'static>> {
    let mut out = vec![];
    for row in &app.rows {
        row_lines(row, w, &mut out, Lay::Review);
    }
    if !app.partial.is_empty() {
        for chunk in wrap_cols(&app.partial, w) {
            out.push(Line::from(chunk));
        }
    }
    think_tail(app, w, Lay::Review, &mut out);
    out
}

/// Render one transcript row (with its fold, if any) into `out`.
fn row_lines(row: &Row, w: usize, out: &mut Vec<Line<'static>>, lay: Lay) {
    match row {
        // a multi-line task echoes as one row per line, the gutter
        // aligning continuation lines — and wrapped chunks — under the
        // prompt; only the pane's locked one-row preview truncates
        Row::Task(t) => {
            let avail = w.saturating_sub(prompt_w());
            for (j, l) in t.split('\n').enumerate() {
                if lay == Lay::Pane {
                    let (head, gutter) = task_spans(j == 0);
                    out.push(Line::from(vec![
                        head,
                        gutter,
                        Span::raw(truncate_cols(l, avail)),
                    ]));
                    continue;
                }
                for (k, chunk) in wrap_cols(l, avail).into_iter().enumerate() {
                    let (head, gutter) = task_spans(j == 0 && k == 0);
                    out.push(Line::from(vec![head, gutter, Span::raw(chunk)]));
                }
            }
        }
        Row::Line(l) => emit(out, l, w, lay, Style::default(), vec![]),
        Row::Sep => out.push(Line::from("")),
        // the fold travels inside the row: its kind is the variant arm the
        // renderer is already in — there is nothing to disagree with
        Row::Thought(f) => thought_lines(f, w, lay, out),
        Row::Tool { head, fold } => {
            // the head carries the fold-state glyph, like a thought marker:
            // one left rail of ▸/▾ down the transcript, scan it to read
            // the whole fold tree's state
            fold_head(head, fold.expanded, w, out);
            tool_lines(fold, w, lay, out);
        }
        Row::Note(sev, text) => {
            let (bg, err) = match sev {
                crate::ui::Sev::Warn => (WARN_BG, false),
                crate::ui::Sev::Err => (ERR_BG, true),
            };
            emit(out, text, w, lay, note_style(bg, err), vec![]);
        }
    }
}

/// The task row's two lead spans: the prompt on the first physical row,
/// blank alignment everywhere a continuation lands under it.
fn task_spans(first: bool) -> (Span<'static>, Span<'static>) {
    if first {
        (
            Span::styled(PROMPT_HEAD, prompt_style()),
            Span::styled(PROMPT_GUTTER, gutter_style()),
        )
    } else {
        (Span::raw(" ".repeat(prompt_w())), Span::raw(""))
    }
}

/// A reasoning fold: its marker when closed, marker + full body when open.
/// The open marker splits in two — the title is a header, its metadata a
/// footnote — so the eye lands on "thought #3" and skips the counts. The
/// body hangs from the shared fold gutter and leans italic: reasoning is
/// the model's asides, not the answer.
fn thought_lines(f: &Fold, w: usize, lay: Lay, out: &mut Vec<Line<'static>>) {
    if f.expanded {
        let n = f.lines();
        let meta = format!(" · {n} line{}", if n == 1 { "" } else { "s" });
        let meta = match f.duration {
            Some(d) => format!("{meta} · {}", elapsed_str(d)),
            None => meta,
        };
        let title = format!("▾ thought #{}", f.n);
        let title_w = disp_width(&title);
        out.push(Line::from(vec![
            Span::styled(truncate_cols(&title, w), head_style()),
            Span::styled(truncate_cols(&meta, w.saturating_sub(title_w)), dim()),
        ]));
        for l in f.body.lines() {
            guttered(l, w, lay, thought_style(), out);
        }
    } else {
        let mut all = f.body.lines();
        let first = all.next().unwrap_or("");
        let marker = thought_folded(f.n, first, all.count());
        out.push(Line::from(Span::styled(truncate_cols(&marker, w), dim())));
    }
}

/// A tool fold: the call is visible even folded — a short tail preview,
/// the full output when open. Bodies hang from the same gutter as
/// thoughts; the output is fact, so it stays upright (no italic).
fn tool_lines(f: &Fold, w: usize, lay: Lay, out: &mut Vec<Line<'static>>) {
    let all: Vec<&str> = f.body.lines().collect();
    if f.expanded {
        for l in all {
            guttered(l, w, lay, dim(), out);
        }
    } else {
        let shown = all.len().min(TOOL_TAIL_SHOWN);
        for l in &all[..shown] {
            guttered(l, w, lay, dim(), out);
        }
        if all.len() > shown {
            guttered(
                &format!("… +{} more lines", all.len() - shown),
                w,
                lay,
                dim(),
                out,
            );
        }
    }
}

/// A fold's head lines: the state glyph on the rail, the head text beside
/// it — wrapped, with continuation chunks indented to hang under the head
/// text so a long command still reads as one call. The glyph's style *is*
/// the state — dim when there is more hidden, bold when the body is open
/// below.
fn fold_head(head: &str, expanded: bool, w: usize, out: &mut Vec<Line<'static>>) {
    let glyph = if expanded { "▾" } else { "▸" };
    let gstyle = if expanded { head_style() } else { dim() };
    let avail = w.saturating_sub(2);
    let mut chunks = wrap_cols(head, avail).into_iter();
    let first = chunks.next().unwrap_or_default();
    out.push(Line::from(vec![
        Span::styled(glyph, gstyle),
        Span::raw(" "),
        Span::styled(first, head_style()),
    ]));
    for chunk in chunks {
        out.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(chunk, head_style()),
        ]));
    }
}

/// The live reasoning block: reasoning streams for seconds, and a frozen
/// pane cannot tell "thinking" from "hung". So the pane (and the review
/// overlay) show the block as it arrives — the number it will fold into,
/// how long it has been running, and the tail that still moves. ThinkEnd
/// folds it once, with its final state, into the transcript; the pane
/// then falls back to blank reserve.
fn think_tail(app: &App, w: usize, lay: Lay, out: &mut Vec<Line<'static>>) {
    if app.think_buf.is_empty() {
        return;
    }
    let all: Vec<&str> = app.think_buf.lines().collect();
    let n = all.len().max(1);
    let mut head = format!(
        "◌ thought #{} · {n} line{}",
        app.next_thought_n(),
        if n == 1 { "" } else { "s" }
    );
    if let Some(d) = app.thinking_for() {
        head.push_str(&format!(" · {}", elapsed_str(d)));
    }
    out.push(Line::from(Span::styled(truncate_cols(&head, w), dim())));
    for l in all.iter().rev().take(THINK_TAIL_SHOWN).rev() {
        guttered(l, w, lay, thought_style(), out);
    }
}

/// One body line of a fold: the shared gutter, then the content — the
/// structure that survives a DIM-blind terminal. A wrapped chunk keeps
/// hanging from the gutter, so the block stays a block; only the pane's
/// live tail cuts the line to one row.
fn guttered(l: &str, w: usize, lay: Lay, style: Style, out: &mut Vec<Line<'static>>) {
    let prefix = vec![Span::styled(FOLD_GUTTER, gutter_style())];
    emit(
        out,
        l,
        w.saturating_sub(disp_width(FOLD_GUTTER)),
        lay,
        style,
        prefix,
    );
}

/// One text row's content, with optional prefix spans: a fold gutter,
/// a continuation indent, or nothing. Pane truncates; flush / review
/// wrap. Folding the Pane vs other branches into one place is the
/// whole point.
fn emit(
    out: &mut Vec<Line<'static>>,
    text: &str,
    avail: usize,
    lay: Lay,
    style: Style,
    prefix: Vec<Span<'static>>,
) {
    if lay == Lay::Pane {
        let mut spans = prefix;
        spans.push(Span::styled(truncate_cols(text, avail), style));
        out.push(Line::from(spans));
        return;
    }
    for chunk in wrap_cols(text, avail) {
        let mut spans = prefix.clone();
        spans.push(Span::styled(chunk, style));
        out.push(Line::from(spans));
    }
}

/// The status bar row: [`bar_text`]'s ledger, dim, truncated to one
/// physical row. Empty string when there is nothing to say.
fn status_row(app: &App, w: usize) -> Line<'static> {
    let bar = bar_text(app, w);
    if bar.is_empty() {
        Line::from("")
    } else {
        Line::from(Span::styled(bar, dim()))
    }
}

// ---- styles: one gate for color, so NO_COLOR covers the TUI like the log --

fn prompt_style() -> Style {
    if color_on() {
        Style::default()
            .fg(Color::LightBlue)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().add_modifier(Modifier::BOLD)
    }
}

fn gutter_style() -> Style {
    if color_on() {
        Style::default().fg(Color::DarkGray)
    } else {
        Style::default()
    }
}

fn dim() -> Style {
    Style::default().add_modifier(Modifier::DIM)
}

/// Reasoning renders as an aside: dimmed *and* italic — a second style
/// axis, not a second hue, so the palette stays at two foreground colors.
fn thought_style() -> Style {
    Style::default().add_modifier(Modifier::DIM | Modifier::ITALIC)
}

fn head_style() -> Style {
    if color_on() {
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().add_modifier(Modifier::BOLD)
    }
}

fn note_style(bg: (u8, u8, u8), err: bool) -> Style {
    if !color_on() {
        return if err {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
    }
    let mut s = Style::default().bg(Color::Rgb(bg.0, bg.1, bg.2));
    if err {
        s = s.fg(Color::White).add_modifier(Modifier::BOLD);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::super::model::{App, CompletionItem, CompletionKind};
    use super::super::update::{dismiss_completion, set_completion, update, Action, Ev};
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

    fn seeded() -> App {
        let mut a = App::new();
        for ev in [
            Ev::Msg(Msg::TaskBegin("count files".into())),
            Ev::Msg(Msg::Think("line one\nline two\nline three".into())),
            Ev::Msg(Msg::ThinkEnd),
            Ev::Msg(Msg::Text("found 3 files".into())),
            Ev::Msg(Msg::Done),
            Ev::Msg(Msg::TaskEnd),
        ] {
            update(&mut a, ev);
        }
        a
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
    fn pane_pads_to_its_floor_so_the_bar_holds_its_row_through_a_fold() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin("t".into())));
        update(&mut a, Ev::Msg(Msg::Think("l1\nl2\nl3\nl4".into())));
        let streaming = texts_of(&pane(&a, 80, 24).lines);
        assert_eq!(
            streaming.len(),
            8,
            "head + 3 tail rows + the 4-row frame: {streaming:?}"
        );
        assert!(streaming[0].starts_with('◌'), "{streaming:?}");

        // the fold's tail is gone: the pane holds its height with blank
        // reserve — the bar keeps its row, and nothing keeps streaming
        // above the input once the thought has folded into the transcript
        update(&mut a, Ev::Msg(Msg::ThinkEnd));
        let folded = texts_of(&pane(&a, 80, 24).lines);
        assert_eq!(
            folded.len(),
            8,
            "the blank reserve holds the floor: {folded:?}"
        );
        assert!(
            folded[..4].iter().all(|t| t.is_empty()),
            "the reserve is blank, not the folded thought: {folded:?}"
        );
        assert!(
            folded[4].starts_with("─────"),
            "the frame follows: {folded:?}"
        );

        // idle keeps the reserve: the bar keeps its row at the bottom
        // of the screen — no blank rows open under it when the task ends
        update(&mut a, Ev::Msg(Msg::TaskEnd));
        let idle = texts_of(&pane(&a, 80, 24).lines);
        assert_eq!(idle.len(), 8, "idle keeps the reserve: {idle:?}");
        assert!(
            idle[..4].iter().all(|t| t.is_empty()),
            "still blank when idle: {idle:?}"
        );
        assert!(
            idle[5].starts_with("❯"),
            "the idle prompt follows it: {idle:?}"
        );
        // the next task starts tight: the floor resets, so the pane
        // collapses to its bare frame until the new task's thinking
        // streams and raises the reserve again
        update(&mut a, Ev::Msg(Msg::TaskBegin("next".into())));
        assert_eq!(pane(&a, 80, 24).lines.len(), 4, "a new task starts tight");
    }
    #[test]
    fn browse_hint_rides_the_ledgers_tail() {
        let mut a = App::new();
        informed(&mut a);
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let bar = bar_text(&a, 120);
        assert!(
            bar.ends_with("browse: ↑↓ PgUp/PgDn g/G · Ctrl-O returns"),
            "{bar}"
        );
        // pinned: it survives widths that shed the whole ledger before it
        let narrow = bar_text(&a, 48);
        assert!(narrow.contains("Ctrl-O returns"), "{narrow}");
    }

    // ---- the transcript ----

    #[test]
    fn flushed_rows_fold_thoughts_and_tool_tails() {
        let a = seeded();
        let texts = texts_of(&flush_lines(&a, 80, 0));
        assert!(
            texts
                .iter()
                .any(|t| t.contains("▸ thought #1 · line one … +2")),
            "{texts:?}"
        );
        assert!(texts.iter().any(|t| t == "found 3 files"));
        // the folded marker previews the first line and hides the rest
        assert!(
            texts
                .iter()
                .all(|t| !t.contains("line two") && !t.contains("line three")),
            "body stays folded behind the preview: {texts:?}"
        );
    }

    #[test]
    fn open_thought_marker_splits_title_from_metadata_and_carries_duration() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin("t".into())));
        update(&mut a, Ev::Msg(Msg::Think("only line".into())));
        for _ in 0..25 {
            update(&mut a, Ev::Tick(super::super::model::TICK));
        }
        update(&mut a, Ev::Msg(Msg::ThinkEnd));
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let row = browse(&a, 80, 10)
            .lines
            .into_iter()
            .find(|l| l.spans.iter().any(|sp| sp.content.contains("thought #1")))
            .expect("marker rendered");
        // title span carries no metadata; the metadata span carries the
        // count (singular) and the measured duration
        let title = &row.spans[0];
        assert_eq!(title.content, "▾ thought #1");
        assert!(
            title
                .style
                .add_modifier
                .contains(ratatui::style::Modifier::BOLD),
            "title is a header"
        );
        let meta = row
            .spans
            .iter()
            .map(|s| s.content.clone())
            .collect::<String>();
        assert!(
            meta.contains("1 line · 3s"),
            "singular, with duration: {meta}"
        );
    }

    #[test]
    fn transcript_tail_takes_the_last_rows_at_the_new_width() {
        let mut a = App::new();
        for i in 0..30 {
            update(&mut a, Ev::Msg(Msg::Text(format!("row {i}\n"))));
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
        let mut a = seeded();
        for i in 0..40 {
            update(&mut a, Ev::Msg(Msg::Text(format!("row {i}\n"))));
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
    fn browse_shows_bodies_and_new_folds_arrive_closed() {
        let mut a = seeded();
        let flushed_then = a.rows.len();
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let texts = browse(&a, 80, 24).texts();
        assert!(texts.iter().any(|t| t.contains("▾ thought #1 · 3 lines")));
        assert!(
            texts.iter().any(|t| t == "│ line one"),
            "browse shows the body on the gutter"
        );
        assert_eq!(texts.len(), 24, "browse fills the screen");
        assert!(texts.last().unwrap().contains("Ctrl-O returns"));
        // back to the REPL: the scrollback is immutable; rows that arrive
        // afterwards print as markers again until the next Ctrl-O
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        update(&mut a, Ev::Msg(Msg::Think("after\n".into())));
        update(&mut a, Ev::Msg(Msg::ThinkEnd));
        let delta = texts_of(&flush_lines(&a, 80, flushed_then));
        assert!(delta.iter().any(|t| t.contains("thought #2")), "{delta:?}");
        assert!(
            delta.iter().all(|t| t != "after"),
            "new folds arrive closed: {delta:?}"
        );
    }

    #[test]
    fn collapsed_tool_shows_short_tail_expanded_shows_all() {
        let mut a = App::new();
        update(
            &mut a,
            Ev::Msg(Msg::Tool {
                name: "Grep".into(),
                summary: "^foo".into(),
                output: (1..=10)
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join("\n"),
            }),
        );
        let texts = texts_of(&flush_lines(&a, 80, 0));
        assert!(
            texts.iter().any(|t| t == "▸ [Grep] ^foo"),
            "head carries the fold glyph: {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "│ 1"),
            "preview rides the gutter: {texts:?}"
        );
        assert!(texts.iter().any(|t| t == "│ … +7 more lines"), "{texts:?}");
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let texts = browse(&a, 80, 24).texts();
        assert!(
            texts.iter().any(|t| t == "│ 10"),
            "expanded tail reaches the end"
        );
        assert!(texts.iter().all(|t| !t.contains("more lines")));
        assert!(
            texts.iter().any(|t| t == "▾ [Grep] ^foo"),
            "glyph flips with the fold"
        );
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

        update(&mut a, Ev::Msg(Msg::Text("partial tail".into())));
        let p = pane(&a, 80, 24);
        let texts = texts_of(&p.lines);
        assert_eq!(
            texts[0], "partial tail",
            "the streamed tail rides above the top rule"
        );
        assert_eq!(
            p.cursor.as_ref().unwrap().row,
            2,
            "caret row follows the tail row"
        );

        update(&mut a, Ev::Msg(Msg::TaskBegin("busy\nsecond line".into())));
        let p = pane(&a, 80, 24);
        let texts = texts_of(&p.lines);
        let locked = &texts[texts.len() - 3];
        assert!(
            locked.starts_with("❯ busy …"),
            "multi-line task locks one row: {locked:?}"
        );
        assert!(p.cursor.is_none(), "no caret while the row is locked");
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
    fn the_bar_still_shows_the_last_reading_after_a_done() {
        let mut a = App::new();
        informed(&mut a);
        let u = Usage {
            input: 2000,
            cache_read: 43_000,
            ..Usage::default()
        };
        update(&mut a, Ev::Msg(Msg::Usage(u)));
        update(&mut a, Ev::Msg(Msg::Done));
        // the fold is the request's closing; the gauge keeps reading the
        // request it just finished — it must not blink
        assert!(
            bar_text(&a, BAR_W).contains("ctx 45.0k/1.0M"),
            "{}",
            bar_text(&a, BAR_W)
        );
        assert_eq!(a.status.turn, u, "the live reading survives the fold");
    }

    #[test]
    fn pane_bar_is_the_ledger() {
        let mut a = seeded();
        informed(&mut a);
        update(
            &mut a,
            Ev::Msg(Msg::Usage(Usage {
                input: 100,
                output: 7,
                ..Usage::default()
            })),
        );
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
        update(&mut a, Ev::Msg(Msg::TaskBegin("run".into())));
        update(&mut a, Ev::Tick(super::super::model::TICK));
        let after = texts_of(&pane(&a, 80, 24).lines).pop().unwrap();
        assert_eq!(after, before, "a running task leaves the ledger alone");
    }

    #[test]
    fn browse_scrolling_reveals_older_rows_and_clamps() {
        let mut a = seeded();
        for i in 0..40 {
            update(&mut a, Ev::Msg(Msg::Text(format!("row {i}\n"))));
        }
        let bottom = browse(&a, 40, 6).texts();
        assert!(bottom.iter().any(|t| t == "row 39"), "{bottom:?}");
        update(&mut a, key(KeyCode::PageUp, KeyModifiers::NONE)); // enter browse, +10
        update(&mut a, key(KeyCode::PageUp, KeyModifiers::NONE));
        let top = browse(&a, 40, 6).texts();
        assert!(
            top.iter().any(|t| t == "row 19"),
            "window moved up: {top:?}"
        );
        assert!(
            !top.iter().any(|t| t == "row 38"),
            "scrolled away from the tail: {top:?}"
        );
        // g clamps to top; Scroll::TOP never overflows the window math
        update(&mut a, key(KeyCode::Char('g'), KeyModifiers::NONE));
        let _ = browse(&a, 40, 6); // must not panic
    }

    #[test]
    fn flushed_lines_wrap_within_the_width() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::Text(format!("{}\n", "x".repeat(200)))));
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
    fn long_lines_wrap_whole_in_flush_and_review() {
        let long = format!("{} {}", "word".repeat(30), "精卫填海");
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::Think(format!("{long}\n"))));
        update(&mut a, Ev::Msg(Msg::ThinkEnd));
        update(&mut a, Ev::Msg(Msg::Text(format!("{long}\n"))));
        update(
            &mut a,
            Ev::Msg(Msg::Tool {
                name: "Grep".into(),
                summary: "long.txt".into(),
                output: long.clone(),
            }),
        );

        // flush: the wrap is baked at the flush-time width — the whole
        // line lands, chunked; answer rows stand alone, body chunks hang
        // from the fold's gutter, so the block still reads as a block.
        // (Fold *markers* stay one row by design: a marker is a summary,
        // the fold is the record.)
        let flushed = texts_of(&flush_lines(&a, 40, 0));
        assert!(flushed.iter().all(|t| disp_width(t) <= 40), "{flushed:?}");
        let answer = flushed
            .iter()
            .filter(|t| {
                !t.starts_with("│ ")
                    && !t.contains("thought #")
                    && !t.starts_with("▸")
                    && !t.starts_with("▾")
                    && !t.is_empty()
            })
            .cloned()
            .collect::<String>();
        assert_eq!(answer, long, "the answer wraps whole: {flushed:?}");
        let body = flushed
            .iter()
            .filter_map(|t| t.strip_prefix("│ "))
            .collect::<String>();
        assert_eq!(
            body, long,
            "the folded tool tail wraps whole on the gutter: {flushed:?}"
        );
        assert!(
            flushed.len() > a.rows.len(),
            "a long row is now more than one physical row: {flushed:?}"
        );

        // review: the same ruler at the live width, re-wrapping per frame
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let texts = browse(&a, 40, 30).texts();
        assert!(texts.iter().all(|t| disp_width(t) <= 40), "{texts:?}");
        let rejoined = texts
            .iter()
            .filter_map(|t| t.strip_prefix("│ "))
            .collect::<String>();
        assert_eq!(
            rejoined,
            format!("{long}{long}"),
            "thought and tool bodies wrap whole: {texts:?}"
        );
        let answer = texts
            .iter()
            .filter(|t| {
                !t.starts_with("│ ")
                    && !t.contains("thought #")
                    && !t.starts_with("▸")
                    && !t.starts_with("▾")
                    && !t.is_empty()
                    && !t.contains("browse:")
            })
            .cloned()
            .collect::<String>();
        assert_eq!(answer, long, "the answer wraps whole: {texts:?}");
        assert!(
            !texts[..texts.len() - 1].iter().any(|t| t.ends_with('…')),
            "review never ellipsizes content (the status bar may still cut): {texts:?}"
        );
    }

    #[test]
    fn fold_hierarchy_is_structural_not_chromatic() {
        // the claim of the gutter: strip every color and modifier and the
        // block still reads as a block — DIM-blind terminals lose nothing
        let _env = crate::test_util::env_lock();
        std::env::set_var("NO_COLOR", "1");
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::Think("reasoned".into())));
        update(&mut a, Ev::Msg(Msg::ThinkEnd));
        update(
            &mut a,
            Ev::Msg(Msg::Tool {
                name: "Grep".into(),
                summary: "foo".into(),
                output: "a\nb".into(),
            }),
        );
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let texts = browse(&a, 80, 12).texts();
        assert!(
            texts.iter().any(|t| t.starts_with("▾ thought #1")),
            "glyph survives: {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "│ reasoned"),
            "gutter survives: {texts:?}"
        );
        assert!(texts.iter().any(|t| t == "│ b"), "tool body too: {texts:?}");
        std::env::remove_var("NO_COLOR");
    }

    #[test]
    fn notes_render_without_background_when_color_is_off() {
        // the negative half of the color gate: NO_COLOR strips backgrounds
        // (the positive half — color-on implies a background — is implicit
        //  in `note_style`'s return value and depends on the harness's tty)
        let _env = crate::test_util::env_lock();
        std::env::set_var("NO_COLOR", "1");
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
        std::env::remove_var("NO_COLOR");
    }

    #[test]
    fn live_thinking_streams_into_the_pane_and_never_flushes_early() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin("refactor".into())));
        update(
            &mut a,
            Ev::Msg(Msg::Think(
                "step one\nstep two\nstep three\nstep four".into(),
            )),
        );
        for _ in 0..10 {
            update(&mut a, Ev::Tick(super::super::model::TICK));
        }

        // the pane shows the block as it arrives: its future number, its
        // running clock, and the tail that still moves
        let texts = texts_of(&pane(&a, 72, 24).lines);
        assert!(
            texts
                .iter()
                .any(|t| t.starts_with("◌ thought #1 · 4 lines · 1s")),
            "{texts:?}"
        );
        assert_eq!(
            texts.iter().filter(|t| t.starts_with("│ step")).count(),
            THINK_TAIL_SHOWN,
            "only the tail moves: {texts:?}"
        );
        assert!(
            !texts.iter().any(|t| t.contains("step one")),
            "the head of the body is not bulk: {texts:?}"
        );

        // nothing of the block lands in the scrollback while it is live
        let flushed = texts_of(&flush_lines(&a, 72, 0));
        assert!(
            flushed
                .iter()
                .all(|t| !t.contains("◌") && !t.contains("step")),
            "the live block never flushes: {flushed:?}"
        );

        // browse reviews the live block too, wrapped
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let texts = browse(&a, 72, 12).texts();
        assert!(
            texts.iter().any(|t| t.contains("◌ thought #1")),
            "{texts:?}"
        );
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));

        // ThinkEnd folds it once, with its final state and measured duration
        update(&mut a, Ev::Msg(Msg::ThinkEnd));
        let texts = texts_of(&flush_lines(&a, 72, 0));
        assert!(
            texts.iter().any(|t| t == "▸ thought #1 · step one … +3"),
            "folded once: {texts:?}"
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

    /// A menu with more candidates than it has rows says how many it
    /// hid.
    #[test]
    fn a_long_menu_says_how_many_more_it_hides() {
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
        assert!(texts.iter().any(|t| t == "  … +2 more"), "{texts:?}");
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

    /// The review overlay shows the streaming partial — the same line the
    /// pane shows live.
    #[test]
    fn the_review_overlay_shows_the_streaming_partial() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::Text("partial tail".into())));
        update(&mut a, key(KeyCode::Char('o'), KeyModifiers::CONTROL));
        let texts = browse(&a, 80, 12).texts();
        assert!(texts.iter().any(|t| t == "partial tail"), "{texts:?}");
    }

    /// A task row in the pane's layout is a preview: one physical row per
    /// line of the task, each cut to the width.
    #[test]
    fn a_task_row_in_the_pane_truncates_to_one_row_per_line() {
        let mut out = vec![];
        row_lines(&Row::Task("first\nsecond".into()), 40, &mut out, Lay::Pane);
        let texts = texts_of(&out);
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
        assert!(
            err.spans
                .iter()
                .all(|s| s.style.add_modifier.contains(Modifier::BOLD)),
            "the error is loud"
        );
        assert!(
            warn.spans
                .iter()
                .all(|s| !s.style.add_modifier.contains(Modifier::BOLD)),
            "the warning is not"
        );
    }

    /// A multi-line task echoes as one row per line, the continuation
    /// lines lining up under the prompt.
    #[test]
    fn a_continuation_line_lines_up_under_the_prompt() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin("first\nsecond".into())));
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

    /// A long tool head wraps under its own text, so a long command still
    /// reads as one call.
    #[test]
    fn a_long_tool_head_wraps_under_its_own_text() {
        let mut a = App::new();
        update(
            &mut a,
            Ev::Msg(Msg::Tool {
                name: "Grep".into(),
                summary: format!("$ {}", "echo ".repeat(20)),
                output: "out".into(),
            }),
        );
        let texts = texts_of(&flush_lines(&a, 40, 0));
        assert!(
            texts[0].starts_with("▸ [Grep]"),
            "the head carries the glyph: {texts:?}"
        );
        assert!(
            texts[1].starts_with("  "),
            "the continuation hangs under the head: {texts:?}"
        );
        assert!(
            !texts[1].starts_with("  ▸"),
            "and carries no second glyph: {texts:?}"
        );
    }

    /// A thought with no task behind it has no clock: the live head says
    /// how much there is, not how long it has been.
    #[test]
    fn a_thought_with_no_task_shows_no_clock() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::Think("musing".into())));
        let texts = texts_of(&pane(&a, 72, 24).lines);
        let head = texts
            .iter()
            .find(|t| t.starts_with("◌"))
            .expect("the live block has a head");
        assert!(head.starts_with("◌ thought #1 · 1 line"), "{head}");
        assert!(!head.contains("· 0s"), "no clock without a task: {head}");
    }

    /// With a terminal on stderr the styles carry their colors: the
    /// prompt is blue and bold, the gutter grey, a fold's head yellow, and
    /// a note its background.
    #[cfg(unix)]
    #[test]
    fn the_styles_carry_color_when_stderr_is_a_terminal() {
        use crate::ui::tests::with_a_tty_stderr;
        let _env = crate::test_util::env_lock();
        with_a_tty_stderr(|| {
            assert!(color_on(), "stderr is a terminal now");
            assert_eq!(
                prompt_style().fg,
                Some(Color::LightBlue),
                "the prompt is blue"
            );
            assert!(
                prompt_style().add_modifier.contains(Modifier::BOLD),
                "and bold"
            );
            assert_eq!(
                gutter_style().fg,
                Some(Color::DarkGray),
                "the gutter is grey"
            );
            assert_eq!(
                head_style().fg,
                Some(Color::Yellow),
                "a fold's head is yellow"
            );
            assert!(
                head_style().add_modifier.contains(Modifier::BOLD),
                "and bold"
            );
            // a warning gets the honey background, an error the red one
            let warn = note_style(WARN_BG, false);
            assert_eq!(
                warn.bg,
                Some(Color::Rgb(WARN_BG.0, WARN_BG.1, WARN_BG.2)),
                "the warning's background"
            );
            assert!(
                !warn.add_modifier.contains(Modifier::BOLD),
                "a warning is not an error"
            );
            let err = note_style(ERR_BG, true);
            assert_eq!(
                err.bg,
                Some(Color::Rgb(ERR_BG.0, ERR_BG.1, ERR_BG.2)),
                "the error's background"
            );
            assert_eq!(err.fg, Some(Color::White), "and its text is white");
            assert!(err.add_modifier.contains(Modifier::BOLD), "and it is bold");
        });
    }
}
