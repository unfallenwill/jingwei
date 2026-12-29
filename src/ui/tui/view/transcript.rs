//! One layout supplies the viewport, keyboard navigation and mouse hit tests.
//! Rows have stable indices. Wrapped lines record their position within a row
//! so a resize or an arriving tool result can preserve the reader's anchor.
use super::{
    assistant_inset, fit, inset, markdown, operations, row_lines, text, Row, Theme, THEME,
};
use crate::ui::{disp_width, elapsed_str, tui::model::Report};
use crossterm::event::{KeyCode, MouseButton, MouseEvent, MouseEventKind};
use jingwei::Status;
use ratatui::text::{Line, Span};
use std::collections::HashSet;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Target {
    Group(usize),
    Call(usize, usize),
    More(usize, usize),
}

impl Target {
    fn row(self) -> usize {
        match self {
            Self::Group(r) | Self::Call(r, _) | Self::More(r, _) => r,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Gap(usize),
    Text(usize),
    Control(Target),
    Detail(usize, usize),
}

#[derive(Debug, Clone)]
struct Rendered {
    part: Part,
    offset: usize,
    line: Line<'static>,
}

impl Rendered {
    fn target(&self) -> Option<Target> {
        if let Part::Control(t) = self.part {
            Some(t)
        } else {
            None
        }
    }
}

#[derive(Debug, Default, Clone)]
struct Layout {
    width: usize,
    lines: Vec<Rendered>,
    /// End of each confirmed row. Everything after the last end is provisional.
    ends: Vec<usize>,
    stream: markdown::Stream,
}

impl Layout {
    fn position(&self, target: Target) -> Option<usize> {
        self.lines.iter().position(|l| l.target() == Some(target))
    }

    fn push(&mut self, part: Part, line: Line<'static>) {
        let offset = match self.lines.last() {
            Some(prev) if prev.part == part => {
                prev.offset
                    + prev
                        .line
                        .spans
                        .iter()
                        .map(|s| s.content.len())
                        .sum::<usize>()
                        .max(1)
            }
            _ => 0,
        };
        self.lines.push(Rendered { part, offset, line });
    }

    fn gap(&mut self, row: usize) {
        if !self.lines.is_empty() {
            self.push(Part::Gap(row), Line::default());
        }
    }

    fn assistant(&mut self, row: usize, source: &str) {
        if !self.stream.lines.is_empty() && source.trim_end() == self.stream.source {
            let mut live = std::mem::take(&mut self.stream);
            assistant_inset(&mut live.lines, self.width, true);
            for line in live.lines {
                self.push(Part::Text(row), line);
            }
        } else {
            let mut lines = Vec::new();
            super::assistant_lines(source, self.width, &mut lines);
            for line in lines {
                self.push(Part::Text(row), line);
            }
        }
    }

    fn append(&mut self, index: usize, row: &Row, expanded: &HashSet<Target>) {
        let w = self.width;
        match row {
            Row::Group(group) => {
                self.gap(index);
                if let Some(intent) = &group.intent {
                    self.assistant(index, &text(intent));
                }
                let target = Target::Group(index);
                let open = expanded.contains(&target);
                self.push(Part::Control(target), operations::summary(group, open, w));
                if !open {
                    return;
                }
                for (i, call) in group.calls.iter().enumerate() {
                    let item = Target::Call(index, i);
                    let show = expanded.contains(&item);
                    self.push(
                        Part::Control(item),
                        operations::item(call, show, i + 1 == group.calls.len(), w),
                    );
                    if show {
                        let more = Target::More(index, i);
                        let all = expanded.contains(&more);
                        let (detail, overflow) = operations::detail(call, w, all);
                        for line in detail {
                            self.push(Part::Detail(index, i), line);
                        }
                        if overflow {
                            let label = if all { "▴ Show less" } else { "▸ Show all" };
                            let pad = if w > 21 { "        " } else { "" };
                            self.push(
                                Part::Control(more),
                                Line::styled(fit(&format!("{pad}{label}"), w), THEME.accent),
                            );
                        }
                    }
                }
            }
            Row::Report(report) => {
                self.gap(index);
                self.push(Part::Text(index), report_line(report, w));
            }
            Row::Assistant(entry) => {
                self.gap(index);
                self.assistant(index, &text(entry));
            }
            _ => {
                if matches!(row, Row::UserMessage(_)) {
                    self.gap(index);
                }
                let mut lines = vec![];
                row_lines(row, w, &mut lines);
                for line in lines {
                    self.push(Part::Text(index), line);
                }
            }
        }
    }

    fn sync(&mut self, rows: &[Row], source: &str, w: usize, expanded: &HashSet<Target>) {
        if self.width != w {
            *self = Self {
                width: w,
                ..Self::default()
            };
        }
        let source = source.trim_end();
        let rebuild = self.ends.len() != rows.len();
        if !rebuild && source == self.stream.source {
            return;
        }
        if rebuild {
            self.lines
                .truncate(self.ends.last().copied().unwrap_or_default());
            for (index, row) in rows.iter().enumerate().skip(self.ends.len()) {
                self.append(index, row, expanded);
                self.ends.push(self.lines.len());
            }
        }
        let base = self.ends.last().copied().unwrap_or_default();
        if source.is_empty() {
            self.lines.truncate(base);
            self.stream = Default::default();
            return;
        }
        let mut changed = self.stream.update(source, w - inset(w), &THEME);
        if rebuild {
            changed = 0;
        }
        if changed == 0 {
            self.lines.truncate(base);
            self.gap(rows.len());
        } else {
            self.lines.truncate(base + usize::from(base > 0) + changed);
        }
        let mut suffix = self.stream.lines[changed..].to_vec();
        let first = self.stream.lines[..changed]
            .iter()
            .all(|l| l.spans.is_empty());
        assistant_inset(&mut suffix, w, first);
        for line in suffix {
            self.push(Part::Text(rows.len()), line);
        }
    }
}

fn report_line(report: &Report, w: usize) -> Line<'static> {
    let (label, style) = match report.status {
        Status::Completed => ("Worked for", THEME.muted),
        Status::Cancelled if report.duration.is_none() => ("Interrupted", THEME.warning),
        Status::Cancelled => ("Interrupted after", THEME.warning),
        Status::Failed => ("Failed after", THEME.error),
        Status::MaxTurns => ("Turn limit after", THEME.warning),
    };
    let time = report
        .duration
        .map(|d| format!(" {}", elapsed_str(d)))
        .unwrap_or_default();
    Line::styled(fit(&format!("  {label}{time}"), w), style)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Point {
    line: usize,
    column: usize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Transcript {
    layout: Layout,
    expanded: HashSet<Target>,
    focused: bool,
    selected: Option<Target>,
    top: usize,
    pad: usize,
    height: usize,
    pinned: bool,
    unread: bool,
    press: Option<Point>,
    selection: Option<(Point, Point)>,
    reveal: Option<Target>,
}

impl Transcript {
    pub fn invalidate(&mut self, row: usize) {
        self.layout.ends.truncate(row);
    }

    pub fn notify(&mut self) {
        self.unread |= self.pinned || self.press.is_some();
    }

    pub fn bottom(&mut self) {
        self.focused = false;
        self.pinned = false;
        self.unread = false;
        self.selection = None;
        self.press = None;
        self.selected = None;
        self.reveal = None;
    }

    pub fn is_focused(&self) -> bool {
        self.focused
    }

    pub(super) fn hint(&self) -> Option<&'static str> {
        if self.selection.is_some() {
            Some("  Ctrl+Y Copy · Esc Clear")
        } else if self.unread {
            Some("  ↓ New messages · End to return")
        } else if self.focused {
            Some("  ↑↓ Navigate · Enter Expand · Esc Back · End Latest · F2 Input")
        } else if self.pinned {
            Some("  ↓ Latest · End to return")
        } else {
            None
        }
    }

    fn last_top(&self) -> usize {
        self.layout.lines.len().saturating_sub(self.height)
    }

    fn show(&mut self, line: usize) {
        self.pad = self.height.saturating_sub(self.layout.lines.len());
        self.top = self
            .top
            .min(line)
            .max((line + 1).saturating_sub(self.height))
            .min(self.last_top());
    }

    pub(super) fn render(
        &mut self,
        rows: &[Row],
        preview: &str,
        w: usize,
        height: usize,
    ) -> Vec<Line<'static>> {
        let old_anchor = self.layout.lines.get(self.top).map(|l| (l.part, l.offset));
        let resized = self.layout.width != w;
        let reflow = resized || self.layout.ends.len() < rows.len();
        if resized {
            self.selection = None;
            self.press = None;
        }
        self.layout.sync(rows, preview, w, &self.expanded);
        self.height = height;
        let len = self.layout.lines.len();
        if !self.pinned && self.press.is_none() {
            self.top = self.last_top();
            self.pad = height.saturating_sub(len);
        } else {
            if reflow {
                if let Some((part, offset)) = old_anchor {
                    if let Some(i) = self
                        .layout
                        .lines
                        .iter()
                        .rposition(|l| l.part == part && l.offset <= offset)
                    {
                        self.top = i;
                    }
                }
            }
            if self.unread && !resized && self.reveal.is_none() {
                // An initially short history is bottom-aligned. Preserve the
                // blank rows above it too while the reader is inspecting it.
                self.top = self.top.min(len.saturating_sub(1));
                self.pad = self.pad.min(height.saturating_sub(1));
            } else {
                self.top = self.top.min(self.last_top());
                self.pad = height.saturating_sub(len);
            }
        }
        if let Some(t) = self.reveal.take() {
            if let Some(i) = self.layout.position(t) {
                self.show(i);
                if self.expanded.contains(&t) {
                    let limit = i + height.saturating_sub(1).min(6);
                    self.show(limit.min(len.saturating_sub(1)));
                }
            }
        }
        let mut out = vec![Line::default(); self.pad];
        for (index, l) in self
            .layout
            .lines
            .iter()
            .enumerate()
            .skip(self.top)
            .take(height.saturating_sub(self.pad))
        {
            let mut line = l.line.clone();
            if self.focused && self.selected.is_some() && l.target() == self.selected {
                focus_arrow(&mut line);
            }
            if let Some((a, b)) = self.selection {
                if index >= a.line && index <= b.line {
                    highlight(&mut line, columns(index, a, b), &THEME);
                }
            }
            out.push(line);
        }
        out
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self, rows: &[Row], w: usize, from: usize) -> Vec<Line<'static>> {
        let mut layout = Layout::default();
        layout.sync(rows, "", w, &self.expanded);
        let start = if from == 0 {
            0
        } else {
            layout
                .ends
                .get(from - 1)
                .copied()
                .unwrap_or(layout.lines.len())
        };
        layout
            .lines
            .into_iter()
            .skip(start)
            .map(|l| l.line)
            .collect()
    }
}

impl Transcript {
    fn scroll(&mut self, amount: isize) {
        self.selection = None;
        self.press = None;
        self.selected = None;
        let down = amount > 0;
        let padding = self.height.saturating_sub(self.layout.lines.len());
        let shift = self.pad.saturating_sub(padding).min(amount.max(0) as usize);
        self.pad -= shift;
        let amount = amount - shift as isize;
        let top = self.top.saturating_add_signed(amount);
        if down && top >= self.last_top() && self.pad <= padding {
            self.bottom();
        } else if self.pinned || self.focused || top != self.top {
            self.pinned = true;
            self.top = top.min(self.last_top());
        }
    }

    fn select(&mut self, target: Target) {
        self.selected = Some(target);
        self.pinned = true;
        if let Some(i) = self.layout.position(target) {
            self.show(i);
        }
    }

    fn toggle(&mut self, target: Target) {
        self.pinned = true;
        self.selected = Some(target);
        self.selection = None;
        self.reveal = Some(target);
        if !self.expanded.remove(&target) {
            self.expanded.insert(target);
            if let Target::More(_, _) = target {
                // The control moves below the newly revealed text.
                self.reveal = None;
            }
        }
        self.invalidate(target.row());
    }

    fn navigate(&mut self, down: bool) {
        let at = self.selected.and_then(|t| self.layout.position(t));
        let next = if down {
            let start = at.map_or(self.top, |i| i + 1);
            self.layout
                .lines
                .iter()
                .enumerate()
                .skip(start)
                .find_map(|(i, l)| Some((i, l.target()?)))
        } else {
            let end = at
                .unwrap_or(self.top + self.height)
                .min(self.layout.lines.len());
            self.layout.lines[..end]
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, l)| Some((i, l.target()?)))
        };
        if let Some((i, t)) = next {
            if (self.top.saturating_sub(1)..=self.top + self.height).contains(&i) {
                self.select(t);
                return;
            }
        }
        // While paging through long details, keep looking beyond the last
        // chosen control. Restarting at the viewport edge would loop back.
        let previous = self.selected;
        self.scroll(if down { 1 } else { -1 });
        if self.pinned {
            self.selected = previous;
        }
    }

    fn back(&mut self) {
        if self.selection.take().is_some() {
            return;
        }
        if let Some(t) = self.selected {
            if self.expanded.contains(&t) {
                self.toggle(t);
                return;
            }
            let parent = match t {
                Target::More(r, i) => Some(Target::Call(r, i)),
                Target::Call(r, _) => Some(Target::Group(r)),
                Target::Group(_) => None,
            };
            if let Some(parent) = parent {
                self.toggle(parent);
                return;
            }
        }
        self.focused = false;
        self.bottom();
    }

    /// Handle transcript keys without stealing the editor's history controls.
    pub fn key(&mut self, key: KeyCode) -> bool {
        match key {
            KeyCode::F(2) => {
                self.focused = !self.focused;
                if self.focused {
                    self.pinned = true;
                    if self.selected.is_none() {
                        self.selected = self
                            .layout
                            .lines
                            .iter()
                            .skip(self.top)
                            .take(self.height)
                            .rev()
                            .find_map(Rendered::target);
                    }
                } else {
                    self.selection = None;
                    if !self.unread && self.top == self.last_top() {
                        self.bottom();
                    }
                }
            }
            KeyCode::PageUp | KeyCode::PageDown => {
                self.focused = true;
                let step = self.height.saturating_sub(1).max(1) as isize;
                self.scroll(if key == KeyCode::PageUp { -step } else { step });
            }
            KeyCode::End if self.pinned || self.focused => {
                self.focused = false;
                self.bottom();
            }
            KeyCode::Esc if self.focused || self.pinned || self.selection.is_some() => self.back(),
            _ if !self.focused => return false,
            KeyCode::Home => self.scroll(isize::MIN),
            KeyCode::Up | KeyCode::Down => self.navigate(key == KeyCode::Down),
            KeyCode::Enter | KeyCode::Right => {
                if let Some(t) = self.selected {
                    if key == KeyCode::Right && self.expanded.contains(&t) {
                        self.navigate(true);
                    } else {
                        self.toggle(t);
                    }
                } else {
                    self.navigate(true);
                }
            }
            KeyCode::Left => self.back(),
            KeyCode::Char(_) => {
                self.bottom();
                return false;
            }
            _ => (),
        }
        true
    }

    pub fn mouse(&mut self, event: MouseEvent) {
        let y = event.row as usize;
        let x = event.column as usize;
        match event.kind {
            MouseEventKind::ScrollUp => {
                self.scroll(-3);
                return;
            }
            MouseEventKind::ScrollDown => {
                self.scroll(3);
                return;
            }
            MouseEventKind::Down(MouseButton::Left) => {
                self.press = None;
                self.selection = None;
                if y >= self.height {
                    self.bottom();
                    return;
                }
            }
            MouseEventKind::Drag(MouseButton::Left) | MouseEventKind::Up(MouseButton::Left) => (),
            _ => return,
        }
        let lines = &self.layout.lines;
        if lines.is_empty() || self.height == 0 {
            return;
        }
        let point = Point {
            line: (self.top + y.min(self.height - 1).saturating_sub(self.pad)).min(lines.len() - 1),
            column: x,
        };
        if matches!(event.kind, MouseEventKind::Down(_)) {
            if y >= self.pad {
                self.press = Some(point);
            }
            return;
        }
        let Some(start) = self.press else {
            return;
        };
        if start != point {
            self.selection = Some((start.min(point), start.max(point)));
            self.pinned = true;
        }
        if matches!(event.kind, MouseEventKind::Up(_)) {
            self.press = None;
            if start == point && self.selection.is_none() {
                if let Some(t) = self.layout.lines.get(start.line).and_then(Rendered::target) {
                    self.focused = true;
                    self.toggle(t);
                } else if !self.pinned {
                    self.bottom();
                }
            }
        }
    }

    pub fn copy(&mut self) -> Option<String> {
        let (a, b) = self.selection.take()?;
        let mut text = String::new();
        for i in a.line..=b.line {
            let line = &self.layout.lines.get(i)?.line;
            let range = columns(i, a, b);
            if i != a.line {
                text.push('\n');
            }
            let mut col = 0;
            for g in line.to_string().graphemes(true) {
                let next = col + disp_width(g);
                if col < range.end && next > range.start {
                    text.push_str(g);
                }
                col = next;
            }
        }
        (!text.is_empty()).then_some(text)
    }
}

fn columns(i: usize, a: Point, b: Point) -> std::ops::Range<usize> {
    let start = if i == a.line { a.column } else { 0 };
    let end = if i == b.line {
        b.column + 1
    } else {
        usize::MAX
    };
    start..end
}

fn focus_arrow(line: &mut Line<'static>) {
    for (index, span) in line.spans.iter().enumerate() {
        let text = span.content.trim_start();
        if let Some(rest) = text.strip_prefix(['▸', '▾', '▴']) {
            let arrow = &text[..text.len() - rest.len()];
            let pad = " ".repeat(span.content.len() - text.len());
            let focused = [
                Span::styled(pad, span.style),
                Span::styled(arrow.to_owned(), THEME.focus),
                Span::styled(rest.to_owned(), span.style),
            ];
            line.spans.splice(index..=index, focused);
            break;
        }
    }
}

fn highlight(line: &mut Line<'static>, columns: std::ops::Range<usize>, theme: &Theme) {
    let selection = if line.style == theme.user {
        theme.user_selection
    } else {
        theme.selection
    };
    let mut col = 0;
    for span in std::mem::take(&mut line.spans) {
        for g in span.content.graphemes(true) {
            let next = col + disp_width(g);
            let style = if col < columns.end && next > columns.start {
                span.style.patch(selection)
            } else {
                span.style
            };
            if let Some(s) = line.spans.last_mut().filter(|s| s.style == style) {
                s.content.to_mut().push_str(g);
            } else {
                line.spans.push(Span::styled(g.to_string(), style));
            }
            col = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{buffer::Buffer, layout::Rect, style::Modifier, widgets::Widget};

    #[test]
    fn selection_is_visible_on_both_the_canvas_and_user_surface_and_keeps_whole_characters() {
        let t = Theme::new(true, false);
        let area = Rect::new(0, 0, 8, 1);
        for (base, expected) in [(t.canvas, t.selection), (t.user, t.user_selection)] {
            let mut row = Line::styled("a精卫b", base);
            highlight(&mut row, 2..4, &t);
            assert_eq!(row.to_string(), "a精卫b");
            let mut buffer = Buffer::empty(area);
            row.render(area, &mut buffer);
            for x in [1, 3] {
                assert_eq!(buffer[(x, 0)].fg, expected.fg.unwrap());
                assert_eq!(buffer[(x, 0)].bg, expected.bg.unwrap());
                assert_ne!(buffer[(x, 0)].bg, base.bg.unwrap());
            }
            for x in [0, 5, 7] {
                assert_eq!(buffer[(x, 0)].bg, base.bg.unwrap());
            }
        }
        let t = Theme::new(false, false);
        let mut row = Line::styled("abc", t.user);
        highlight(&mut row, 1..2, &t);
        assert!(row.spans[1].style.add_modifier.contains(Modifier::REVERSED));
    }

    #[test]
    fn focusing_a_disclosure_only_underlines_the_arrow() {
        let mut row = Line::styled("  ▸ Read 精卫.md", THEME.secondary);
        focus_arrow(&mut row);
        let underline: String = row
            .spans
            .iter()
            .filter(|span| span.style.add_modifier.contains(Modifier::UNDERLINED))
            .map(|span| span.content.as_ref())
            .collect();
        assert_eq!(underline, "▸");
        assert_eq!(row.to_string(), "  ▸ Read 精卫.md");
    }
}
