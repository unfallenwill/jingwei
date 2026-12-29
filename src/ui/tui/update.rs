//! TUI update: the event-to-state transition, pure. `update` takes the app
//! and one event and returns whatever action the outside world must perform
//! (submit a task, cancel the agent, nothing). Every rule below — editing,
//! history recall, scroll clamping, follow-the-tail, inline navigation — is
//! unit-tested without a terminal.

use super::input::*;
use super::model::{App, Phase, Row, Task};
#[cfg(test)]
use super::model::{CompletionItem, CompletionKind};
use super::theme::tr;
use crate::ui::Msg;
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent};
use std::time::Duration;

/// What the run loop should do after an update.
#[derive(PartialEq, Eq, Debug)]
pub enum Action {
    /// Start a task or add input to the current run.
    Submit(String),
    Copy(String),
    Cancel,
    /// Nothing — just redraw.
    None,
}

pub enum Ev {
    Key(KeyEvent),
    Mouse(MouseEvent),
    Paste(String),
    Msg(Msg),
    /// A heartbeat carrying the *measured* time since the previous tick.
    /// The shell owns the clock and reads it once; the update only
    /// accumulates — so elapsed time stays true under load (missed ticks
    /// carry bigger deltas) while remaining a pure function of events.
    Tick(Duration),
}

pub fn update(app: &mut App, ev: Ev) -> Action {
    if !matches!(ev, Ev::Tick(_)) {
        app.messages.dismiss_notice();
    }
    match ev {
        Ev::Tick(dt) => tick(app, dt),
        Ev::Msg(m) => msg(app, m),
        Ev::Mouse(event) => {
            app.messages.mouse(event);
            if app.messages.is_focused() {
                dismiss_completion(app);
            }
            Action::None
        }
        Ev::Paste(p) => {
            app.messages.edit();
            let p = p.replace("\r\n", "\n").replace('\r', "\n");
            input_insert(app, &crate::ui::clean_line(&p));
            Action::None
        }
        Ev::Key(k) => key(app, k),
    }
}

fn tick(app: &mut App, dt: Duration) -> Action {
    if let Some(t) = &mut app.status.task {
        t.elapsed += dt;
    }
    Action::None
}

fn msg(app: &mut App, m: Msg) -> Action {
    if matches!(&m, Msg::Note { .. } | Msg::Banner(_) | Msg::TaskEnd(_)) {
        app.messages.notify();
    }
    match m {
        Msg::Banner(b) => app.rows.push(Row::Line(b)),
        Msg::TaskBegin => {
            app.summary = Default::default();
            app.status.task = Some(Task {
                recorded_end: false,
                elapsed: Duration::ZERO,
                phase: Phase::Waiting,
                preview: String::new(),
                queued: Default::default(),
            });
            app.cancel_sent = false;
            dismiss_completion(app);
        }
        Msg::Event(e) => super::conversation::receive(app, e),
        Msg::TaskEnd(error) => {
            if let Some(reason) = error {
                let recorded = matches!(app.trace.entries.last().map(|e|&e.record),Some(jingwei::Record::RunEnd{error:Some(s),..}) if *s==reason);
                if !recorded {
                    app.rows.push(Row::Note(crate::ui::Sev::Err, reason))
                }
            }
            if let Some(t) = app.status.task.take() {
                if !t.queued.is_empty() {
                    app.rows.push(Row::Note(
                        crate::ui::Sev::Warn,
                        format!(
                            "{} {} · {}",
                            tr("Undelivered messages:", "未送达消息"),
                            t.queued.len(),
                            tr("↑ to recall", "↑ 恢复")
                        ),
                    ))
                }
                if !t.recorded_end {
                    super::conversation::interrupted(app)
                }
            }
            app.cancel_sent = false;
        }
        Msg::Note { sev, text } => app.rows.push(Row::Note(sev, text)),
    }
    Action::None
}

fn key(app: &mut App, k: KeyEvent) -> Action {
    // A release is not a key. A terminal that reports event types sends
    // one for every press, and acting on it would type every character
    // twice. A repeat is the key still down — that one acts.
    if k.kind == KeyEventKind::Release {
        return Action::None;
    }
    input_mode(app, k)
}

fn ctrl_c_ladder(app: &mut App) -> Action {
    if !app.cancel_sent {
        app.cancel_sent = true;
        return Action::Cancel;
    }
    app.quit = true;
    Action::None
}

fn input_mode(app: &mut App, k: KeyEvent) -> Action {
    if k.code == KeyCode::Char('y') && k.modifiers.contains(KeyModifiers::CONTROL) {
        return app.messages.copy().map_or(Action::None, Action::Copy);
    }
    if k.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(k.code, KeyCode::Char('_' | '/' | '7'))
    {
        app.messages.edit();
        undo(app);
        dismiss_completion(app);
        return Action::None;
    }
    // Cancel first, then exit.
    if matches!(k.code, KeyCode::Char('c')) && k.modifiers.contains(KeyModifiers::CONTROL) {
        if k.kind == KeyEventKind::Repeat {
            return Action::None;
        }
        if app.working() {
            return ctrl_c_ladder(app);
        } else {
            input_clear(app);
        }
        return Action::None;
    }
    // Completion keys (Tab / Esc / arrows) outrank the editor: while the
    // menu is up, these keys belong to it, not to the cursor.
    if app.completion.is_some() {
        match k.code {
            KeyCode::Tab => {
                apply_completion(app);
                return Action::None;
            }
            KeyCode::BackTab => {
                completion_up(app);
                return Action::None;
            }
            KeyCode::Esc => {
                dismiss_completion(app);
                return Action::None;
            }
            KeyCode::Up => {
                completion_up(app);
                return Action::None;
            }
            KeyCode::Down => {
                completion_down(app);
                return Action::None;
            }
            KeyCode::Enter
                if k.modifiers.is_empty()
                    && app.completion.as_ref().is_some_and(|c| c.explicit) =>
            {
                apply_completion(app);
            }
            _ => {}
        }
    } else {
        // No menu up — Tab inserts a literal tab if the cursor is past
        // column 1 of an empty line and nothing else applies. We have
        // no use for that today, so swallow it silently.
        if matches!(k.code, KeyCode::Tab) {
            return Action::None;
        }
    }
    if !k.modifiers.contains(KeyModifiers::CONTROL) && app.messages.key(k.code) {
        dismiss_completion(app);
        return Action::None;
    }
    match k.code {
        // Shift-Enter (and Ctrl-Enter, where the terminal reports it)
        // break the line instead of submitting
        KeyCode::Enter
            if k.modifiers
                .intersects(KeyModifiers::SHIFT | KeyModifiers::CONTROL) =>
        {
            input_insert(app, "\n");
            Action::None
        }
        KeyCode::Enter => {
            let line = app.input.text.trim().to_string();
            if app.working() && line.starts_with('/') {
                app.messages.notify();
                app.rows.push(Row::Note(
                    crate::ui::Sev::Warn,
                    tr(
                        "Commands are unavailable while a task runs",
                        "运行期间无法执行命令",
                    )
                    .into(),
                ));
                return Action::None;
            }
            if line == "/" {
                input_clear(app);
                dismiss_completion(app);
                return Action::None;
            }
            if line.is_empty() {
                return Action::None;
            }
            if app.cancel_sent || app.status.task.as_ref().is_some_and(|t| t.recorded_end) {
                return Action::None;
            }
            Action::Submit(line)
        }
        // A control character is not text. A terminal that reports a text
        // event it has no key for sends key number 0, and a NUL in the
        // input line is invisible: it would be typed, and never seen.
        KeyCode::Char(c)
            if !c.is_control()
                && !k
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            input_insert(app, &c.to_string());
            Action::None
        }
        // Ctrl-J is the line break that works on every terminal: in raw
        // mode it arrives as exactly this key event
        KeyCode::Char('j') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            input_insert(app, "\n");
            Action::None
        }
        KeyCode::Backspace => {
            if k.modifiers.contains(KeyModifiers::CONTROL) {
                delete_word_back(app);
            } else {
                delete_grapheme_back(app);
            }
            Action::None
        }
        KeyCode::Delete => {
            delete_grapheme_forward(app);
            Action::None
        }
        KeyCode::Left => {
            move_cursor(app, -1);
            Action::None
        }
        KeyCode::Right => {
            move_cursor(app, 1);
            Action::None
        }
        // Home/End are line-wise: they clamp to the current line's bounds
        KeyCode::Home => {
            let i = app.input.caret();
            let start = app.input.text[..i].rfind('\n').map_or(0, |p| p + 1);
            app.input.cursor = start;
            Action::None
        }
        KeyCode::End => {
            let i = app.input.caret();
            let end = app.input.text[i..]
                .find('\n')
                .map_or(app.input.text.len(), |p| i + p);
            app.input.cursor = end;
            Action::None
        }
        KeyCode::Up => {
            history(app, -1);
            Action::None
        }
        KeyCode::Down => {
            history(app, 1);
            Action::None
        }
        KeyCode::Char('u') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            input_clear(app);
            Action::None
        }
        KeyCode::Char('w') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            delete_word_back(app);
            Action::None
        }
        KeyCode::Char('d') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if app.input.text.is_empty() && !app.working() {
                app.quit = true;
            } else {
                delete_grapheme_forward(app);
            }
            Action::None
        }
        KeyCode::Char('o') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            dismiss_completion(app);
            app.messages.toggle_task(&app.rows);
            Action::None
        }
        _ => Action::None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::TICK;
    use super::*;

    use crossterm::event::{KeyEventKind, KeyEventState};

    fn key(code: KeyCode, mods: KeyModifiers) -> Ev {
        Ev::Key(KeyEvent {
            code,
            modifiers: mods,
            kind: KeyEventKind::Press,
            state: KeyEventState::NONE,
        })
    }

    /// A key event of a given kind: a terminal that reports event types
    /// sends a release for every press, and a repeat for every
    /// auto-repeat.
    fn key_kind(code: KeyCode, mods: KeyModifiers, kind: KeyEventKind) -> Ev {
        Ev::Key(KeyEvent {
            code,
            modifiers: mods,
            kind,
            state: KeyEventState::NONE,
        })
    }

    fn drive(app: &mut App, evs: Vec<Ev>) -> Vec<Action> {
        evs.into_iter()
            .map(|e| {
                let action = update(app, e);
                if let Action::Submit(s) = &action {
                    accepted(app, s.clone())
                }
                action
            })
            .collect()
    }

    /// Type a string the way a person types it: every character is its
    /// own key event, and a line break is Ctrl-J — the key the terminal
    /// sends for it, not a character.
    fn type_str(app: &mut App, s: &str) {
        for c in s.chars() {
            if c == '\n' {
                drive(app, vec![key(KeyCode::Char('j'), KeyModifiers::CONTROL)]);
                continue;
            }
            drive(app, vec![key(KeyCode::Char(c), KeyModifiers::NONE)]);
        }
    }

    #[test]
    fn paste_clear_and_undo_keep_a_grapheme_aligned_draft() {
        let mut app = App::new();
        type_str(&mut app, "ab");
        app.input.cursor = 1;
        let block = "精卫 👩‍💻\r\n".repeat(1000);
        assert_eq!(update(&mut app, Ev::Paste(block)), Action::None);
        assert_eq!(app.input.text.matches('\n').count(), 1000);
        let frame = super::super::view::pane(&app, 80, 24);
        assert_eq!(frame.lines.len(), 11);
        let undo = || key(KeyCode::Char('_'), KeyModifiers::CONTROL);
        let pasted = app.input.text.clone();
        update(&mut app, key(KeyCode::Char('u'), KeyModifiers::CONTROL));
        update(&mut app, undo());
        assert_eq!(app.input.text, pasted);
        update(&mut app, undo());
        assert_eq!(app.input.text, "ab");
        assert_eq!(app.input.cursor, 1);
        app.input.history.push("old".into());
        app.input.hist_pos = 1;
        drive(
            &mut app,
            vec![
                key(KeyCode::Up, KeyModifiers::NONE),
                key(KeyCode::Down, KeyModifiers::NONE),
            ],
        );
        assert_eq!(app.input.cursor, 1);
    }

    #[test]
    fn cancel_repeat_and_submit_while_stopping_leave_the_draft_intact() {
        let mut a = App::new();
        update(&mut a, Ev::Msg(Msg::TaskBegin));
        type_str(&mut a, "keep");
        let cancel = |kind| key_kind(KeyCode::Char('c'), KeyModifiers::CONTROL, kind);
        assert_eq!(update(&mut a, cancel(KeyEventKind::Press)), Action::Cancel);
        update(&mut a, cancel(KeyEventKind::Repeat));
        assert!(!a.quit);
        assert_eq!(
            update(&mut a, key(KeyCode::Enter, KeyModifiers::NONE)),
            Action::None
        );
        assert_eq!(a.input.text, "keep");
    }

    // ---- the editor ----

    #[test]
    fn editor_inserts_moves_and_deletes_by_grapheme() {
        let mut a = App::new();
        type_str(&mut a, "hé精卫");
        assert_eq!(a.input.text, "hé精卫");
        drive(&mut a, vec![key(KeyCode::Left, KeyModifiers::NONE)]); // before 卫
        drive(&mut a, vec![key(KeyCode::Backspace, KeyModifiers::NONE)]); // kill 精
        assert_eq!(a.input.text, "hé卫");
        assert_eq!(a.input.cursor, "hé".len());
        drive(&mut a, vec![key(KeyCode::Delete, KeyModifiers::NONE)]); // kill 卫
        assert_eq!(a.input.text, "hé");
        drive(&mut a, vec![key(KeyCode::Home, KeyModifiers::NONE)]);
        type_str(&mut a, "X");
        assert_eq!(a.input.text, "Xhé");
    }

    #[test]
    fn editor_editing_combining_marks_keeps_them_whole() {
        let mut a = App::new();
        type_str(&mut a, "e\u{301}x"); // é as e + combining acute, then x
        drive(&mut a, vec![key(KeyCode::Left, KeyModifiers::NONE)]); // caret after the é, before x
        drive(&mut a, vec![key(KeyCode::Backspace, KeyModifiers::NONE)]);
        assert_eq!(
            a.input.text, "x",
            "the whole grapheme went, not its mark alone"
        );
        assert_eq!(a.input.cursor, 0);
    }

    /// The input method's shape: the committed text arrives as ordinary
    /// characters, one key event each, and every one of them lands.
    #[test]
    fn a_committed_chinese_line_lands_whole() {
        let mut a = App::new();
        type_str(&mut a, "精卫填海");
        assert_eq!(
            a.input.text, "精卫填海",
            "every character the IME sent is here"
        );
        assert_eq!(a.input.cursor, "精卫填海".len(), "the caret is at the end");
        // and a pasted one lands whole too
        let mut b = App::new();
        drive(&mut b, vec![Ev::Paste("精卫填海".into())]);
        assert_eq!(b.input.text, "精卫填海", "the paste landed whole");
    }

    /// A terminal that reports event types sends a release for every
    /// press. Acting on it would type every character twice.
    #[test]
    fn a_key_release_does_nothing() {
        let mut a = App::new();
        drive(
            &mut a,
            vec![key_kind(
                KeyCode::Char('a'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )],
        );
        drive(
            &mut a,
            vec![key_kind(
                KeyCode::Char('a'),
                KeyModifiers::NONE,
                KeyEventKind::Release,
            )],
        );
        assert_eq!(a.input.text, "a", "the release did not type a second 'a'");
        let acts = drive(
            &mut a,
            vec![key_kind(
                KeyCode::Enter,
                KeyModifiers::NONE,
                KeyEventKind::Release,
            )],
        );
        assert_eq!(acts, vec![Action::None], "a released Enter does not submit");
        assert_eq!(a.input.text, "a", "the text is still there");
    }

    /// A repeat is the key still down — it acts, like the press it
    /// repeats.
    #[test]
    fn a_key_repeat_types_again() {
        let mut a = App::new();
        drive(
            &mut a,
            vec![key_kind(
                KeyCode::Char('a'),
                KeyModifiers::NONE,
                KeyEventKind::Repeat,
            )],
        );
        assert_eq!(
            a.input.text, "a",
            "the repeat typed, like the press it repeats"
        );
    }

    /// A control character is not text: a terminal that has text but no
    /// key for it reports key number 0, and a NUL in the input line is
    /// invisible — typed, and never seen.
    #[test]
    fn a_control_character_is_not_text() {
        let mut a = App::new();
        drive(
            &mut a,
            vec![key_kind(
                KeyCode::Char('\0'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )],
        );
        assert_eq!(a.input.text, "", "a NUL is not typed");
        assert_eq!(a.input.cursor, 0, "and the caret did not move");
    }

    #[test]
    fn editor_word_and_line_deletes() {
        let mut a = App::new();
        type_str(&mut a, "one two  three");
        drive(&mut a, vec![key(KeyCode::Char('w'), KeyModifiers::CONTROL)]);
        assert_eq!(a.input.text, "one two ", "Ctrl-W kills 'three'");
        drive(&mut a, vec![key(KeyCode::Char('w'), KeyModifiers::CONTROL)]);
        assert_eq!(
            a.input.text, "one",
            "Ctrl-W kills 'two' with the space before it"
        );
        drive(&mut a, vec![key(KeyCode::Char('u'), KeyModifiers::CONTROL)]);
        assert_eq!(a.input.text, "");
    }

    #[test]
    fn enter_submits_clears_the_line_and_remembers_history() {
        let mut a = App::new();
        type_str(&mut a, "count *.rs");
        let acts = drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::Submit("count *.rs".into())]);
        assert_eq!(a.input.text, "", "the line clears for the next task");
        assert_eq!(a.input.cursor, 0);
        // history recall parks and returns a fresh draft
        type_str(&mut a, "abc");
        drive(&mut a, vec![key(KeyCode::Up, KeyModifiers::NONE)]);
        assert_eq!(a.input.text, "count *.rs");
        drive(&mut a, vec![key(KeyCode::Down, KeyModifiers::NONE)]);
        assert_eq!(a.input.text, "abc", "down returns to the parked draft");
    }

    #[test]
    fn ctrl_j_and_shift_enter_break_lines_backspace_joins() {
        let mut a = App::new();
        type_str(&mut a, "one");
        drive(&mut a, vec![key(KeyCode::Char('j'), KeyModifiers::CONTROL)]);
        assert_eq!(a.input.text, "one\n", "Ctrl-J breaks the line");
        type_str(&mut a, "two");
        drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::SHIFT)]);
        assert_eq!(a.input.text, "one\ntwo\n", "Shift-Enter breaks the line");
        // a multi-line draft submits whole
        type_str(&mut a, "three");
        let acts = drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::Submit("one\ntwo\nthree".into())]);
        // Home is line-wise: the caret stops at the start of its line
        let mut b = App::new();
        type_str(&mut b, "aa\nbb");
        drive(&mut b, vec![key(KeyCode::Home, KeyModifiers::NONE)]);
        assert_eq!(b.input.cursor, "aa\n".len());
        // Backspace over the line break joins the lines
        drive(&mut b, vec![key(KeyCode::Backspace, KeyModifiers::NONE)]);
        assert_eq!(b.input.text, "aabb");
    }

    #[test]
    fn paste_keeps_line_breaks_and_stays_editable_while_working() {
        let mut a = App::new();
        drive(&mut a, vec![Ev::Paste("one\ntwo".into())]);
        assert_eq!(a.input.text, "one\ntwo", "pasted breaks survive");
        drive(&mut a, vec![Ev::Msg(Msg::TaskBegin)]);
        drive(&mut a, vec![Ev::Paste("three".into())]);
        assert_eq!(
            a.input.text, "one\ntwothree",
            "the editor stays editable while working"
        );
    }

    #[test]
    fn empty_enter_and_ctrl_d_on_text_are_gentle() {
        let mut a = App::new();
        assert_eq!(
            drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]),
            vec![Action::None]
        );
        type_str(&mut a, "ab");
        drive(&mut a, vec![key(KeyCode::Left, KeyModifiers::NONE)]);
        drive(&mut a, vec![key(KeyCode::Char('d'), KeyModifiers::CONTROL)]); // deletes forward
        assert_eq!(a.input.text, "a");
        assert!(!a.quit);
        drive(&mut a, vec![key(KeyCode::Char('c'), KeyModifiers::CONTROL)]); // clears, not quit
        assert_eq!(a.input.text, "");
        assert!(!a.quit);
        drive(&mut a, vec![key(KeyCode::Char('d'), KeyModifiers::CONTROL)]); // empty: quit
        assert!(a.quit);
    }

    #[test]
    fn removed_exit_command_reaches_the_normal_command_handler() {
        let mut a = App::new();
        type_str(&mut a, " /exit ");
        let acts = drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::Submit("/exit".into())]);
        assert!(!a.quit);
    }

    #[test]
    fn ticks_accumulate_measured_deltas_not_fixed_steps() {
        let mut a = App::new();
        drive(&mut a, vec![Ev::Msg(Msg::TaskBegin)]);
        // a busy loop skips ticks; the next tick carries the whole gap
        drive(&mut a, vec![Ev::Tick(TICK), Ev::Tick(TICK * 7)]);
        assert_eq!(a.status.task.as_ref().unwrap().elapsed, TICK * 8);
    }

    #[test]
    fn ctrl_c_cancels_when_working_clears_when_idle_twice_exits() {
        let mut a = App::new();
        drive(&mut a, vec![Ev::Msg(Msg::TaskBegin)]);
        let acts = drive(&mut a, vec![key(KeyCode::Char('c'), KeyModifiers::CONTROL)]);
        assert_eq!(acts, vec![Action::Cancel]);
        assert!(a.cancel_sent);
        assert!(!a.quit);
        drive(&mut a, vec![key(KeyCode::Char('c'), KeyModifiers::CONTROL)]);
        assert!(a.quit, "second Ctrl-C while cancelling exits");
        // idle: Ctrl-C just clears the line
        let mut b = App::new();
        type_str(&mut b, "draft");
        drive(&mut b, vec![key(KeyCode::Char('c'), KeyModifiers::CONTROL)]);
        assert_eq!(b.input.text, "");
        assert!(!b.quit);
    }

    #[test]
    fn input_while_working_submits_and_can_be_recalled() {
        let mut a = App::new();
        drive(&mut a, vec![Ev::Msg(Msg::TaskBegin)]);
        type_str(&mut a, "  look at y first  ");
        assert_eq!(a.input.text, "  look at y first  ");
        let acts = drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::Submit("look at y first".into())]);
        assert!(a.input.text.is_empty());
        drive(&mut a, vec![key(KeyCode::Up, KeyModifiers::NONE)]);
        assert_eq!(a.input.text, "look at y first");
    }
    #[test]
    fn commands_are_refused_while_working() {
        let mut a = App::new();
        drive(&mut a, vec![Ev::Msg(Msg::TaskBegin)]);
        type_str(&mut a, "/model x");
        let acts = drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::None]);
        assert_eq!(a.input.text, "/model x", "the draft is kept");
        assert!(a
            .rows
            .iter()
            .any(|r| format!("{r:?}").contains("Commands are unavailable")));
    }

    // ---- the slash-command menu ----

    fn fake_candidates(kind: CompletionKind, prefix: &str) -> Vec<CompletionItem> {
        match kind {
            CompletionKind::Command => vec![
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
            ],
            CompletionKind::EffortArg => vec![],
            CompletionKind::ThemeArg | CompletionKind::LanguageArg => vec![],
            CompletionKind::ModelArg => vec![
                CompletionItem {
                    insert: "mini-fast".into(),
                    label: "mini-fast".into(),
                    description: "default".into(),
                    trailing_space: false,
                },
                CompletionItem {
                    insert: "large".into(),
                    label: "large".into(),
                    description: "large".into(),
                    trailing_space: false,
                },
            ],
        }
        .into_iter()
        .filter(|c| {
            c.insert.starts_with(prefix)
                || c.label.trim_start_matches('/').starts_with(prefix)
                || prefix.is_empty()
        })
        .collect()
    }

    #[test]
    fn detect_lists_commands_for_empty_or_partial_slash() {
        assert_eq!(detect_completion(""), None);
        assert_eq!(detect_completion("count files"), None);
        assert_eq!(
            detect_completion("/"),
            Some((CompletionKind::Command, String::new()))
        );
        assert_eq!(
            detect_completion("/mod"),
            Some((CompletionKind::Command, "mod".into()))
        );
        assert_eq!(
            detect_completion("/model"),
            Some((CompletionKind::Command, "model".into()))
        );
        assert_eq!(
            detect_completion("/xyz"),
            Some((CompletionKind::Command, "xyz".into()))
        );
    }

    #[test]
    fn detect_transitions_to_model_arg_on_space() {
        assert_eq!(
            detect_completion("/model "),
            Some((CompletionKind::ModelArg, String::new()))
        );
        assert_eq!(
            detect_completion("/model m"),
            Some((CompletionKind::ModelArg, "m".into()))
        );
        assert_eq!(
            detect_completion("/model m "),
            None,
            "no completion after the arg + space"
        );
    }

    #[test]
    fn detect_closes_the_menu_after_no_arg_commands() {
        assert_eq!(detect_completion("/quit "), None);
        assert_eq!(detect_completion("/help "), None);
    }

    #[test]
    fn set_completion_keeps_selection_across_same_kind_same_prefix() {
        let mut a = App::new();
        let cands = fake_candidates(CompletionKind::Command, "");
        set_completion(&mut a, CompletionKind::Command, "", cands.clone());
        a.completion.as_mut().unwrap().selected = 1;
        // refresh with the same kind + prefix: selection survives
        set_completion(&mut a, CompletionKind::Command, "", cands);
        assert_eq!(a.completion.as_ref().unwrap().selected, 1);
    }

    #[test]
    fn set_completion_resets_selection_on_prefix_change() {
        let mut a = App::new();
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        a.completion.as_mut().unwrap().selected = 2;
        // the prefix narrowed: a fresh menu — selection returns to the top
        set_completion(
            &mut a,
            CompletionKind::Command,
            "mo",
            fake_candidates(CompletionKind::Command, "mo"),
        );
        assert_eq!(a.completion.as_ref().unwrap().selected, 0);
    }

    #[test]
    fn set_completion_clamps_selection_when_candidates_shrink() {
        let mut a = App::new();
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        a.completion.as_mut().unwrap().selected = 3; // past the end after filtering
        set_completion(
            &mut a,
            CompletionKind::Command,
            "mo",
            fake_candidates(CompletionKind::Command, "mo"),
        );
        let c = a.completion.as_ref().unwrap();
        assert!(
            c.selected < c.candidates.len(),
            "selected clamps into the new list"
        );
    }

    #[test]
    fn completion_up_and_down_wrap_within_candidates() {
        let mut a = App::new();
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        let c = a.completion.as_mut().unwrap();
        assert_eq!(c.selected, 0);
        completion_up(&mut a);
        let c = a.completion.as_ref().unwrap();
        assert_eq!(
            c.selected,
            c.candidates.len() - 1,
            "Up from the top wraps to the bottom"
        );
        completion_down(&mut a);
        assert_eq!(
            a.completion.as_ref().unwrap().selected,
            0,
            "Down from the bottom wraps to the top"
        );
    }

    #[test]
    fn apply_completion_replaces_prefix_and_appends_trailing_space() {
        let mut a = App::new();
        type_str(&mut a, "/mod");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "mod",
            fake_candidates(CompletionKind::Command, "mod"),
        );
        assert!(apply_completion(&mut a));
        assert_eq!(
            a.input.text, "/model ",
            "the prefix is replaced and a space follows"
        );
        assert_eq!(
            a.input.cursor,
            "/model ".len(),
            "caret sits after the inserted text"
        );
    }

    #[test]
    fn apply_completion_for_arg_does_not_add_trailing_space() {
        let mut a = App::new();
        type_str(&mut a, "/model mini");
        set_completion(
            &mut a,
            CompletionKind::ModelArg,
            "mini",
            fake_candidates(CompletionKind::ModelArg, "mini"),
        );
        assert!(apply_completion(&mut a));
        assert_eq!(
            a.input.text, "/model mini-fast",
            "model key replaces prefix in place"
        );
        assert_eq!(a.input.cursor, "/model mini-fast".len());
    }

    #[test]
    fn tab_with_no_menu_is_a_no_op() {
        let mut a = App::new();
        type_str(&mut a, "/mod");
        a.completion = None;
        let before = a.input.text.clone();
        drive(&mut a, vec![key(KeyCode::Tab, KeyModifiers::NONE)]);
        assert_eq!(a.input.text, before, "Tab without a menu does nothing");
    }

    #[test]
    fn tab_while_menu_open_applies_the_highlighted_row() {
        let mut a = App::new();
        type_str(&mut a, "/mod");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "mod",
            fake_candidates(CompletionKind::Command, "mod"),
        );
        let acts = drive(&mut a, vec![key(KeyCode::Tab, KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::None]);
        assert!(
            a.input.text.starts_with("/model "),
            "Tab applied the selected row"
        );
    }

    #[test]
    fn arrows_while_menu_open_navigate_instead_of_recalling_history() {
        let mut a = App::new();
        type_str(&mut a, "/");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        // history is empty; Up/Down would otherwise be no-ops on history too,
        // so instead seed the menu and assert selection moves
        drive(&mut a, vec![key(KeyCode::Down, KeyModifiers::NONE)]);
        assert_eq!(
            a.completion.as_ref().unwrap().selected,
            1,
            "Down advanced the highlight"
        );
        drive(&mut a, vec![key(KeyCode::Up, KeyModifiers::NONE)]);
        assert_eq!(a.completion.as_ref().unwrap().selected, 0, "Up went back");
    }

    #[test]
    fn esc_dismisses_the_menu_without_changing_input() {
        let mut a = App::new();
        type_str(&mut a, "/mod");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "mod",
            fake_candidates(CompletionKind::Command, "mod"),
        );
        drive(&mut a, vec![key(KeyCode::Esc, KeyModifiers::NONE)]);
        assert!(a.completion.is_none());
        assert_eq!(a.input.text, "/mod", "Esc closes the menu, not the input");
    }

    #[test]
    fn submitting_a_command_clears_the_menu() {
        let mut a = App::new();
        type_str(&mut a, "/help");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "help",
            fake_candidates(CompletionKind::Command, "help"),
        );
        let acts = drive(&mut a, vec![key(KeyCode::Enter, KeyModifiers::NONE)]);
        assert!(a.completion.is_none(), "the menu closes when Enter fires");
        assert_eq!(acts, vec![Action::Submit("/help".into())]);
    }

    #[test]
    fn working_drops_any_open_menu() {
        let mut a = App::new();
        type_str(&mut a, "/");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        drive(&mut a, vec![Ev::Msg(Msg::TaskBegin)]);
        assert!(a.completion.is_none(), "TaskBegin closes the menu");
    }

    // ---- the gaps the slice asked for ---------------------------------------

    /// A banner is a line of the transcript, like any other.
    #[test]
    fn a_banner_lands_as_a_line_of_the_transcript() {
        let mut a = App::new();
        drive(&mut a, vec![Ev::Msg(Msg::Banner("jingwei 0.1.0".into()))]);
        assert!(matches!(&a.rows[..],[Row::Line(t)] if t=="jingwei 0.1.0"));
    }

    /// A key the terminal reports as anything but a press does nothing at
    /// all — a release must not type.
    #[test]
    fn a_key_that_is_not_a_press_does_nothing() {
        let mut a = App::new();
        type_str(&mut a, "draft");
        let before = a.input.text.clone();
        let acts = drive(
            &mut a,
            vec![Ev::Key(KeyEvent {
                code: KeyCode::Char('x'),
                modifiers: KeyModifiers::NONE,
                kind: KeyEventKind::Release,
                state: KeyEventState::NONE,
            })],
        );
        assert_eq!(acts, vec![Action::None]);
        assert_eq!(a.input.text, before, "a released key types nothing");
    }

    /// A command that takes no argument closes the menu whether the
    /// trailing space is there or an argument followed it.
    #[test]
    fn a_no_arg_command_with_an_argument_offers_nothing() {
        assert_eq!(detect_completion("/quit now"), None);
        assert_eq!(detect_completion("/help now"), None);
    }

    /// A command that takes one argument offers nothing once a second
    /// argument follows.
    #[test]
    fn a_command_with_too_many_arguments_offers_nothing() {
        assert_eq!(detect_completion("/model a b"), None);
    }

    /// A command name is completed against itself before the space: the
    /// menu offers the command until the user means it.
    #[test]
    fn a_command_name_is_completed_before_the_space() {
        assert_eq!(
            detect_completion("/help"),
            Some((CompletionKind::Command, "help".into()))
        );
    }

    /// An unknown command with a space after it is not a command at all:
    /// the menu closes rather than offering nonsense.
    #[test]
    fn an_unknown_command_with_a_space_offers_nothing() {
        assert_eq!(detect_completion("/xyz "), None);
    }

    /// The highlight never runs past the last candidate: a refresh with
    /// fewer candidates clamps it back into the list.
    #[test]
    fn the_highlight_never_runs_past_the_last_candidate() {
        let mut a = App::new();
        let cands = fake_candidates(CompletionKind::Command, "");
        set_completion(&mut a, CompletionKind::Command, "", cands.clone());
        a.completion.as_mut().unwrap().selected = 2;
        // the same kind and the same prefix, but a shorter list
        set_completion(&mut a, CompletionKind::Command, "", vec![cands[0].clone()]);
        let c = a.completion.as_ref().unwrap();
        assert_eq!(c.selected, 0, "clamped onto the last candidate");
    }

    /// An empty candidate list leaves the highlight where it was: there
    /// is nothing to point at.
    #[test]
    fn an_empty_candidate_list_leaves_the_highlight_at_the_top() {
        let mut a = App::new();
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        a.completion.as_mut().unwrap().selected = 1;
        set_completion(&mut a, CompletionKind::Command, "", vec![]);
        let c = a.completion.as_ref().unwrap();
        assert!(c.candidates.is_empty(), "the list is empty");
        assert_eq!(c.selected, 0, "and the highlight sits at the top");
    }

    /// Moving the highlight with nothing to move it — no menu, or an
    /// empty one — does nothing at all.
    #[test]
    fn moving_the_highlight_with_nothing_to_move_it_does_nothing() {
        let mut a = App::new();
        completion_up(&mut a);
        completion_down(&mut a);
        assert!(a.completion.is_none(), "still no menu");
        set_completion(&mut a, CompletionKind::Command, "", vec![]);
        completion_up(&mut a);
        completion_down(&mut a);
        assert_eq!(
            a.completion.as_ref().unwrap().selected,
            0,
            "an empty list has nothing to move"
        );
    }

    /// Applying a completion with no menu open changes nothing and says
    /// so.
    #[test]
    fn applying_a_completion_with_no_menu_does_nothing() {
        let mut a = App::new();
        type_str(&mut a, "/mod");
        let before = a.input.text.clone();
        assert!(!apply_completion(&mut a), "no menu, nothing applied");
        assert_eq!(a.input.text, before, "and the line is untouched");
    }

    /// BackTab moves the highlight up, the way Shift-Tab does in every
    /// other menu.
    #[test]
    fn back_tab_moves_the_highlight_up_in_the_menu() {
        let mut a = App::new();
        type_str(&mut a, "/");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        drive(&mut a, vec![key(KeyCode::BackTab, KeyModifiers::NONE)]);
        let c = a.completion.as_ref().unwrap();
        assert_eq!(
            c.selected,
            c.candidates.len() - 1,
            "BackTab wraps to the bottom"
        );
    }

    /// A key neither the menu nor the editor uses is ignored: it types
    /// nothing and asks for nothing.
    #[test]
    fn a_key_the_input_does_not_use_is_ignored() {
        let mut a = App::new();
        type_str(&mut a, "/");
        set_completion(
            &mut a,
            CompletionKind::Command,
            "",
            fake_candidates(CompletionKind::Command, ""),
        );
        let acts = drive(&mut a, vec![key(KeyCode::F(5), KeyModifiers::NONE)]);
        assert_eq!(acts, vec![Action::None]);
        assert_eq!(a.input.text, "/", "the key typed nothing");
    }

    /// Ctrl-Backspace kills the word before the caret, the way Ctrl-W
    /// does.
    #[test]
    fn a_control_backspace_deletes_the_word_before_the_caret() {
        let mut a = App::new();
        type_str(&mut a, "one two");
        drive(&mut a, vec![key(KeyCode::Backspace, KeyModifiers::CONTROL)]);
        assert_eq!(a.input.text, "one", "the word and the space before it go");
        assert_eq!(a.input.cursor, "one".len());
    }

    /// The right arrow lands on the next character — and on nothing else
    /// at the end of the line.
    #[test]
    fn the_right_arrow_lands_on_the_next_character() {
        let mut a = App::new();
        type_str(&mut a, "abc");
        drive(&mut a, vec![key(KeyCode::Left, KeyModifiers::NONE)]);
        assert_eq!(a.input.cursor, 2);
        drive(&mut a, vec![key(KeyCode::Right, KeyModifiers::NONE)]);
        assert_eq!(a.input.cursor, 3, "the caret is back at the end");
    }

    /// End is line-wise: it lands at the end of the caret's line, and
    /// stops before a line break.
    #[test]
    fn the_end_key_lands_on_the_end_of_the_line() {
        let mut a = App::new();
        type_str(&mut a, "one\ntwo");
        drive(&mut a, vec![key(KeyCode::Home, KeyModifiers::NONE)]);
        drive(&mut a, vec![key(KeyCode::End, KeyModifiers::NONE)]);
        assert_eq!(
            a.input.cursor,
            "one\ntwo".len(),
            "End on the last line is the end of the text"
        );
        // on the first line, End stops before the break
        a.input.cursor = 0;
        drive(&mut a, vec![key(KeyCode::End, KeyModifiers::NONE)]);
        assert_eq!(a.input.cursor, "one".len(), "End stops at the line break");
    }

    /// With no history behind it, the recall keys do nothing.
    #[test]
    fn a_key_with_nothing_behind_it_is_ignored() {
        let mut a = App::new();
        type_str(&mut a, "draft");
        drive(&mut a, vec![key(KeyCode::Up, KeyModifiers::NONE)]);
        assert_eq!(a.input.text, "draft", "an empty history recalls nothing");
        assert_eq!(a.input.cursor, "draft".len());
    }
}
