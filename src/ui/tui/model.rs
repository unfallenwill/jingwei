//! TUI state: the model half of model/update/view. Everything here is plain
//! data — no instants, no terminal, no channels — so every rule the UI obeys
//! (projection, scrolling, editing, the status bar) is a fact about this data
//! that a test can pin.

use crate::ui::{Sev, Usage};
use jingwei::{Entry, Record};
use std::{collections::VecDeque, sync::Arc, time::Duration};

/// The one heartbeat cadence; the task clock accumulates the *measured*
/// deltas each tick carries (see [`crate::ui::tui::update::Ev::Tick`]). Keeping
/// time *in the state* (not read from the wall clock at render time) is
/// what makes views deterministic and testable.
pub const TICK: Duration = Duration::from_secs(1);

#[derive(Clone, Debug)]
pub enum Row {
    UserMessage(String),
    Line(String),
    Assistant(Arc<Entry>),
    Group(Group),
    Report(Report),
    Summary(String),
    File(String, String, String),
    Note(Sev, String),
}

/// Transcript rows are append-only. Their indices stay unique even after
/// switching sessions, where tool IDs and run numbers can be reused.
#[derive(Clone, Debug)]
pub struct Group {
    // The first group row is unique across session switches and follow-ups.
    pub task: usize,
    pub live_from: Option<usize>,
    pub intermediate: Option<Arc<Entry>>,
    pub calls: Vec<Call>,
}

/// Reference the same redacted entries as Trace, including after a model switch.
#[derive(Clone, Debug)]
pub struct Call {
    pub response: Arc<Entry>,
    pub block: usize,
    pub result: CallResult,
}

#[derive(Clone, Debug)]
pub enum CallResult {
    Pending,
    Recorded(Arc<Entry>),
    Missing,
}

impl Call {
    pub fn request(&self) -> &serde_json::Value {
        let Record::Response { content, .. } = &self.response.record else {
            unreachable!("calls belong to response blocks")
        };
        &content[self.block]
    }
    pub fn outcome(&self) -> Option<&Record> {
        match &self.result {
            CallResult::Recorded(entry) => Some(&entry.record),
            _ => None,
        }
    }
    pub fn status(&self) -> &str {
        match self.outcome() {
            Some(Record::ToolResult {
                error_kind: Some(kind),
                ..
            }) if kind == "unknown" => "unknown",
            Some(Record::ToolResult { status, .. }) => status,
            _ if matches!(self.result, CallResult::Pending) => "pending",
            _ => "unknown",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub status: jingwei::Status,
    pub duration: Option<Duration>,
}

/// The line editor: text plus a byte-cursor kept on grapheme boundaries.
/// The text may contain '\n' — Ctrl-J and Shift-Enter break the line, and
/// the view renders one row per line with the caret's row tracked.
/// History navigation swaps the draft out and back.
#[derive(Clone, Debug, Default)]
pub struct Input {
    pub text: String,
    pub cursor: usize,
    pub history: Vec<String>,
    /// The in-progress draft parked while walking history.
    pub draft: Option<(String, usize)>,
    pub undo: VecDeque<super::input::Undo>,
    pub hist_pos: usize,
}

impl Input {
    /// The cursor's byte offset, floored to a char boundary. Every editor
    /// op goes through here; a stray non-boundary index is a bug in one of
    /// them — caught loudly in debug, healed forward in release.
    pub fn caret(&self) -> usize {
        let clamped = self.cursor.min(self.text.len());
        debug_assert!(
            self.text.is_char_boundary(clamped),
            "cursor {} left the grapheme grid — an editor op is broken",
            self.cursor
        );
        floor_boundary(&self.text, clamped)
    }
}

/// The healing itself, separate so it is testable: a non-boundary index
/// moves forward to the next boundary.
fn floor_boundary(text: &str, i: usize) -> usize {
    let mut i = i.min(text.len());
    while i < text.len() && !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub task: Option<Task>,
    pub turn: Usage,
    pub total: Usage,
}

/// Session facts the bar renders but events never change: who is being
/// talked to and what the limit is. Set once by the frontend (which owns
/// the config); defaults are "unknown", and every segment keyed on them
/// simply does not appear.
#[derive(Clone, Debug, Default)]
pub struct Info {
    pub model: String,
    pub effort: &'static str,
    /// `--context-size`; 0 = unknown → no ctx gauge.
    pub context_limit: u64,
}

#[derive(Clone, Debug)]
pub enum Phase {
    Waiting,
    Thinking,
    Responding,
    Tool(String),
    Retrying { attempt: u32, limit: u32 },
    Finishing,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub recorded_end: bool,
    pub elapsed: Duration,
    pub phase: Phase,
    pub preview: String,
    /// Redacted previews awaiting UserMessage records, including the first.
    pub queued: VecDeque<String>,
}

#[derive(Clone, Debug)]
pub struct App {
    pub rows: Vec<Row>,
    pub trace: jingwei::trace::Trace,
    pub messages: super::view::Transcript,
    pub summary: super::conversation::Summary,
    pub input: Input,
    pub status: Status,
    /// Static session facts for the bar (see [`Info`]).
    pub info: Info,
    /// Ctrl-C was sent to the running agent; a second one exits.
    pub cancel_sent: bool,
    pub quit: bool,
    pub completion: Option<Completion>,
}

/// One row in the slash-command menu. `insert` is what Tab writes into
/// the input (replacing the prefix the menu was filtering on); `label`
/// is what the row shows. `trailing_space` means "the candidate ends a
/// word" — Tab appends one space and keeps the menu open for the next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionItem {
    pub insert: String,
    pub label: String,
    pub description: String,
    pub trailing_space: bool,
}

/// What the menu is currently offering — drives candidate collection
/// and what the menu appends on accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionKind {
    /// `/<something>` — the slash-command name itself.
    Command,
    /// `/model <something>` — a model key from settings.json.
    ModelArg,
    EffortArg,
    ThemeArg,
    LanguageArg,
}

/// The slash-command menu: which completions are on offer, what was
/// filtered, and which row is highlighted. The view decides where to
/// draw it; the update decides when to show, filter, and apply.
#[derive(Clone, Debug)]
pub struct Completion {
    pub kind: CompletionKind,
    /// The exact substring of input.text that completion is filtering
    /// on — the last whitespace-separated word (the one the caret is in
    /// for command, or the second arg for model). Replacing this
    /// with the chosen `insert` is the whole effect of Tab.
    pub prefix: String,
    /// All candidates for this kind, after filtering by `prefix`.
    pub candidates: Vec<CompletionItem>,
    pub selected: usize,
    pub explicit: bool,
}

impl Completion {
    pub fn new(kind: CompletionKind, prefix: &str, candidates: Vec<CompletionItem>) -> Self {
        // selected defaults to 0 (the top row); if the filtered list is
        // empty, the menu is still drawn but says nothing — so the user
        // sees their typo is unrecognised, not that the menu vanished.
        Self {
            kind,
            prefix: prefix.to_string(),
            candidates,
            selected: 0,
            explicit: false,
        }
    }
}

impl App {
    pub fn new() -> Self {
        Self {
            rows: vec![],
            trace: Default::default(),
            messages: Default::default(),
            summary: Default::default(),
            input: Input::default(),
            status: Status::default(),
            info: Info::default(),
            cancel_sent: false,
            quit: false,

            completion: None,
        }
    }

    pub fn working(&self) -> bool {
        self.status.task.is_some()
    }
}
impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caret_floors_to_boundaries_and_heals_forward() {
        let mut input = Input {
            text: "精卫".into(),
            cursor: 0,
            ..Default::default()
        };
        // the healing itself: a mid-char byte moves to the next boundary
        assert_eq!(floor_boundary(&input.text, 1), 3);
        assert_eq!(
            floor_boundary(&input.text, 99),
            "精卫".len(),
            "clamped to the end"
        );
        // a healthy cursor passes through untouched
        input.cursor = 3;
        assert_eq!(input.caret(), 3);
        input.cursor = 6;
        assert_eq!(input.caret(), 6);
    }

    #[test]
    fn a_default_app_is_a_fresh_app() {
        let a: App = App::default();
        assert!(a.rows.is_empty(), "no rows yet: {:?}", a.rows);
        assert!(a.completion.is_none(), "no menu yet");
        assert!(!a.quit, "not quitting yet");
    }
}
