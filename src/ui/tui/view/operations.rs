//! Compact descriptions of confirmed operations. Full records live in Trace.
use super::{disp_width, fit, tail, BULLET, THEME};
use crate::ui::tui::model::{Edit, Exploration};
use ratatui::text::{Line, Span};

pub(super) fn exploration(group: &Exploration, w: usize, out: &mut Vec<Line<'static>>) {
    let grouped = group.searches.len() + group.reads.len() > 1;
    let mut prefix = BULLET;
    if grouped {
        out.push(Line::styled(fit("• Explored", w), THEME.muted));
        prefix = "  └ ";
    }
    for (verb, items) in [("Search", &group.searches), ("Read", &group.reads)] {
        if items.is_empty() {
            continue;
        }
        let mut examples = items[..items.len().min(2)]
            .join(", ")
            .replace(char::is_control, " ");
        if items.len() > 2 {
            examples.push_str(&format!(" (+{})", items.len() - 2));
        }
        let label = fit(&format!("{prefix}{verb} "), w);
        let target = tail(&examples, w.saturating_sub(disp_width(&label)));
        out.push(Line::from(vec![
            Span::styled(label, THEME.muted),
            Span::styled(target, THEME.subtle),
        ]));
        prefix = "    ";
    }
}

pub(super) fn edit(edit: &Edit, w: usize, out: &mut Vec<Line<'static>>) {
    let action = if edit.created { "Created" } else { "Edited" };
    let label = fit(&format!("{BULLET}{action} "), w);
    let mut header = Line::from(Span::styled(label, THEME.accent));
    let room = w.saturating_sub(header.width());
    let plus = format!("  +{}", edit.added);
    let minus = format!(" −{}", edit.removed);
    let counts = disp_width(&plus) + disp_width(&minus);
    let show_counts = edit.added + edit.removed > 0 && room >= counts + 6;
    let cols = if show_counts { room - counts } else { room };
    header.push_span(Span::styled(
        tail(&edit.path.replace(char::is_control, " "), cols),
        THEME.strong,
    ));
    if show_counts {
        header.push_span(Span::styled(plus, THEME.added));
        header.push_span(Span::styled(minus, THEME.removed));
    }
    out.push(header);

    let Some((old, new)) = &edit.excerpt else {
        return;
    };
    for (mark, style, fragment) in [("− ", THEME.removed, old), ("+ ", THEME.added, new)] {
        for (offset, line) in fragment.lines().enumerate() {
            let number = edit
                .line
                .map(|n| format!("  {}  ", n.saturating_add(offset as u64)))
                .unwrap_or_else(|| "  ".into());
            let prefix = if number.len() + 4 <= w { &number } else { "" };
            let content = format!("{mark}{}", line.replace(char::is_control, " "));
            out.push(Line::from(vec![
                Span::styled(prefix.to_owned(), THEME.subtle),
                Span::styled(fit(&content, w - prefix.len()), style),
            ]));
        }
    }
}
