//! Editor and completion rules. Candidates can replace only a matching final token.
use super::model::{App, Completion, CompletionItem, CompletionKind};
/// What the menu should currently offer — derived from the input text.
/// Returns `None` when the menu should hide (regular task, complete
/// command with no args expected). The `String` is the substring the
/// menu is filtering on: the last whitespace-separated word of the
/// relevant position (or `""` when the user just typed a space).
pub(super) fn detect_completion(text: &str) -> Option<(CompletionKind, String)> {
    let text = text.trim_start();
    if text.is_empty() || !text.starts_with('/') {
        return None;
    }
    let body = &text[1..];
    let trimmed = body.trim_end();
    let trailing_space = body.len() > trimmed.len();
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();

    if tokens.is_empty() {
        // `/` alone or with trailing whitespace: list every command.
        return Some((CompletionKind::Command, String::new()));
    }

    let cmd = tokens[0];
    let rest = tokens.len() - 1;

    let argument = match cmd {
        "theme" => CompletionKind::ThemeArg,
        "language" => CompletionKind::LanguageArg,
        "effort" => CompletionKind::EffortArg,
        _ => CompletionKind::ModelArg,
    };
    match cmd {
        // Commands that take no arguments: once the user has typed the
        // full name (and a trailing space, signalling they mean it),
        // the menu closes — there is nothing to complete.
        "quit" | "help" if trailing_space || rest >= 1 => None,
        // `/model [arg]` — one optional model key.
        "model" | "effort" | "theme" | "language" => match (rest, trailing_space) {
            (0, false) => Some((CompletionKind::Command, cmd.to_string())),
            (0, true) => Some((argument, String::new())),
            (1, false) => Some((argument, tokens[1].to_string())),
            (1, true) => None,
            _ => None,
        },
        // Unknown command being typed: keep offering command names as
        // long as the user has not yet typed a space.
        other => {
            if trailing_space || rest > 0 {
                None
            } else {
                Some((CompletionKind::Command, other.to_string()))
            }
        }
    }
}

/// Preserve selection only while the same token is being edited.
pub(super) fn set_completion(
    app: &mut App,
    kind: CompletionKind,
    prefix: &str,
    candidates: Vec<CompletionItem>,
) {
    let prefix = prefix.to_string();
    match app.completion.as_mut() {
        Some(c) if c.kind == kind && c.prefix == prefix => {
            c.candidates = candidates;
            if c.selected >= c.candidates.len() {
                c.selected = if c.candidates.is_empty() {
                    0
                } else {
                    c.candidates.len() - 1
                };
            }
        }
        _ => {
            app.completion = Some(Completion::new(kind, &prefix, candidates));
        }
    }
}

/// Hide the menu — Esc, or any input that has decided completion is no
/// longer relevant.
pub(super) fn dismiss_completion(app: &mut App) {
    app.completion = None;
}

/// Move the highlight one row up (wrapping); no-op when the menu is
/// empty.
pub(super) fn completion_up(app: &mut App) {
    if let Some(c) = app.completion.as_mut() {
        if !c.candidates.is_empty() {
            c.explicit = true;
            c.selected = (c.selected + c.candidates.len() - 1) % c.candidates.len();
        }
    }
}

/// Move the highlight one row down (wrapping); no-op when empty.
pub(super) fn completion_down(app: &mut App) {
    if let Some(c) = app.completion.as_mut() {
        if !c.candidates.is_empty() {
            c.explicit = true;
            c.selected = (c.selected + 1) % c.candidates.len();
        }
    }
}

/// Apply the highlighted completion: replace the prefix the menu is
/// filtering on with the candidate's `insert` text, optionally append a
/// trailing space, and leave the caret at the end of what was just
/// inserted. Returns whether anything happened — the caller can ignore
/// it (Tab when nothing is selected is just a no-op).
pub(super) fn apply_completion(app: &mut App) -> bool {
    let Some(c) = app.completion.as_ref() else {
        return false;
    };
    let Some(item) = c.candidates.get(c.selected).cloned() else {
        return false;
    };
    let prefix = c.prefix.clone();

    let cur = app.input.caret();
    let Some(before) = app.input.text.strip_suffix(&prefix) else {
        return false;
    };
    if cur != app.input.text.len() || detect_completion(&app.input.text) != Some((c.kind, prefix)) {
        return false;
    }
    let start = before.len();
    record(
        app,
        start..cur,
        item.insert.len() + usize::from(item.trailing_space),
    );
    app.input.text.truncate(start);
    app.input.text.push_str(&item.insert);
    if item.trailing_space {
        app.input.text.push(' ')
    }
    app.input.cursor = app.input.text.len();
    app.completion = None;
    true
}

// ---- the line editor --------------------------------------------------------
//
// All ops work in place on byte offsets taken from `Input::caret` — no
// prefix/suffix clones, no format!-reassembly: one allocation at most (the
// growth of the String itself).

/// Byte offset of the start of the grapheme before `i` (0 at the front).
fn prev_grapheme_start(text: &str, i: usize) -> usize {
    use unicode_segmentation::UnicodeSegmentation;
    text[..i]
        .grapheme_indices(true)
        .next_back()
        .map_or(0, |(s, _)| s)
}

/// Byte offset just past the grapheme at `i` (`i` when at the end).
fn next_grapheme_end(text: &str, i: usize) -> usize {
    use unicode_segmentation::UnicodeSegmentation;
    text[i..].graphemes(true).next().map_or(i, |g| i + g.len())
}

fn snap_caret(app: &mut App) {
    use unicode_segmentation::UnicodeSegmentation;
    let i = app.input.cursor;
    let s = &app.input.text;
    if i > 0 && i < s.len() {
        app.input.cursor = s
            .grapheme_indices(true)
            .find(|(pos, _)| *pos >= i)
            .map_or(s.len(), |(pos, _)| pos);
    }
}

#[derive(Clone, Debug)]
pub(super) struct Undo {
    range: std::ops::Range<usize>,
    removed: String,
    cursor: usize,
}
fn record(app: &mut App, range: std::ops::Range<usize>, inserted: usize) {
    if range.is_empty() && inserted == 0 {
        return;
    }
    let input = &mut app.input;
    let mut size = range.len() + input.undo.iter().map(|x| x.removed.len()).sum::<usize>();
    while input.undo.len() >= 100 || size > 4 * 1024 * 1024 {
        let Some(old) = input.undo.pop_front() else {
            return;
        };
        size -= old.removed.len();
    }
    input.undo.push_back(Undo {
        range: range.start..range.start + inserted,
        removed: input.text[range].into(),
        cursor: input.caret(),
    });
}
pub(super) fn undo(app: &mut App) {
    if let Some(change) = app.input.undo.pop_back() {
        app.input.text.replace_range(change.range, &change.removed);
        app.input.cursor = change.cursor;
    }
}
pub(super) fn accepted(app: &mut App, line: String) {
    app.input.history.push(line);
    app.input.undo.clear();
    app.input.text.clear();
    app.input.cursor = 0;
    app.input.hist_pos = app.input.history.len();
    app.input.draft = None;
    app.messages.bottom();
    dismiss_completion(app);
}
pub(super) fn input_insert(app: &mut App, s: &str) {
    let i = app.input.caret();
    record(app, i..i, s.len());
    app.input.text.insert_str(i, s);
    app.input.cursor = i + s.len();
    snap_caret(app);
}

pub(super) fn input_clear(app: &mut App) {
    record(app, 0..app.input.text.len(), 0);
    app.input.draft = None;
    app.input.hist_pos = app.input.history.len();
    app.input.text.clear();
    app.input.cursor = 0;
}

pub(super) fn delete_grapheme_back(app: &mut App) {
    let i = app.input.caret();
    let start = prev_grapheme_start(&app.input.text, i);
    record(app, start..i, 0);
    app.input.text.replace_range(start..i, "");
    app.input.cursor = start;
    snap_caret(app);
}

pub(super) fn delete_grapheme_forward(app: &mut App) {
    let i = app.input.caret();
    let end = next_grapheme_end(&app.input.text, i);
    record(app, i..end, 0);
    app.input.text.replace_range(i..end, "");
    snap_caret(app);
}

/// Move by whole graphemes; `d` is -1 (left) or 1 (right).
pub(super) fn move_cursor(app: &mut App, d: i32) {
    let i = app.input.caret();
    app.input.cursor = if d < 0 {
        prev_grapheme_start(&app.input.text, i)
    } else {
        next_grapheme_end(&app.input.text, i)
    };
}

/// Ctrl-W: kill the previous word together with the whitespace before it —
/// repeated presses eat the line word by word.
pub(super) fn delete_word_back(app: &mut App) {
    let i = app.input.caret();
    let before = &app.input.text[..i];
    let cut = before.trim_end().rfind(char::is_whitespace).unwrap_or(0);
    record(app, cut..i, 0);
    app.input.text.replace_range(cut..i, "");
    app.input.cursor = cut;
    snap_caret(app);
}

pub(super) fn history(app: &mut App, d: i32) {
    let h = &mut app.input.history;
    if h.is_empty() {
        return;
    }
    if d > 0 && app.input.hist_pos >= h.len() {
        return;
    }
    if app.input.draft.is_none() {
        app.input.draft = Some((app.input.text.clone(), app.input.cursor));
    }
    let max = h.len();
    let pos = app.input.hist_pos.min(max);
    let next = if d < 0 {
        pos.saturating_sub(1)
    } else {
        (pos + 1).min(max)
    };
    app.input.hist_pos = next;
    app.input.undo.clear();
    (app.input.text, app.input.cursor) = if next == max {
        app.input.draft.take().unwrap_or_default()
    } else {
        (h[next].clone(), h[next].len())
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_completion_cannot_slice_or_replace_middle_of_a_unicode_draft() {
        let mut a = App::new();
        input_insert(&mut a, "/model 中文a");
        set_completion(
            &mut a,
            CompletionKind::ModelArg,
            "中文a",
            vec![CompletionItem {
                label: "model".into(),
                insert: "model".into(),
                description: String::new(),
                trailing_space: false,
            }],
        );
        move_cursor(&mut a, -1);
        assert!(!apply_completion(&mut a));
        assert_eq!(a.input.text, "/model 中文a");
    }
    #[test]
    fn returning_from_history_releases_the_previous_draft() {
        let mut a = App::new();
        a.input.history.push("previous".into());
        input_clear(&mut a);
        input_insert(&mut a, "draft");
        history(&mut a, -1);
        history(&mut a, 1);
        input_insert(&mut a, " changed");
        history(&mut a, -1);
        history(&mut a, 1);
        assert_eq!(a.input.text, "draft changed");
        history(&mut a, -1);
        input_clear(&mut a);
        history(&mut a, 1);
        assert_eq!(a.input.text, "");
    }
    #[test]
    fn joining_emoji_leaves_caret_on_a_grapheme_boundary() {
        let mut a = App::new();
        input_insert(&mut a, "👩💻");
        move_cursor(&mut a, -1);
        input_insert(&mut a, "\u{200d}");
        assert_eq!(a.input.caret(), a.input.text.len());
        delete_grapheme_back(&mut a);
        assert!(a.input.text.is_empty());
    }
}
