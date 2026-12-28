//! TUI state: the model half of model/update/view. Everything here is plain
//! data — no instants, no terminal, no channels — so every rule the UI obeys
//! (folding, scrolling, editing, the status bar) is a fact about this data
//! that a test can pin.

use crate::ui::{Sev, Usage};
use std::time::Duration;

/// The one heartbeat cadence; the task clock accumulates the *measured*
/// deltas each tick carries (see [`crate::ui::tui::update::Ev::Tick`]). Keeping
/// time *in the state* (not read from the wall clock at render time) is
/// what makes views deterministic and testable.
pub const TICK: Duration = Duration::from_millis(120);

/// How many body lines the *live* reasoning block shows — its tail, the
/// part that is still moving: motion, not bulk. (Ctrl-O and the plain
/// log's 20-line echo exist to see the rest.)
pub const THINK_TAIL_SHOWN: usize = 3;

/// The two modes. `Input` is the REPL (editing a line); `Browse` is the
/// expanded review mode: every fold is open and the transcript scrolls.
/// Ctrl-O toggles between them; expansion itself is a ratchet — folds that
/// have been expanded never fold again.
#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum Mode {
    Input,
    Browse,
}

/// One transcript row. A row that folds *owns* its fold — no index into a
/// side table, so a fold can never be lost, duplicated, or rendered with
/// the wrong kind. What kind of fold a row carries *is* the variant:
/// `Thought` holds reasoning, `Tool` a head line plus an output tail —
/// there is no second copy of that fact inside `Fold` to disagree with it.
#[derive(Clone, Debug)]
pub enum Row {
    /// The echoed task this run is working on.
    Task(String),
    /// A finished line of answer text (plain).
    Line(String),
    /// A folded reasoning block (`thought #k`).
    Thought(Fold),
    /// A tool call: header line plus a foldable output tail.
    Tool { head: String, fold: Fold },
    /// A warning or error.
    Note(Sev, String),
    /// A blank separator between runs — layout named as what it is, not a
    /// smuggled `Line("")`.
    Sep,
}

/// A foldable block. `expanded` only ever flips false → true: Ctrl-O opens
/// everything, and what has been open stays open. The kind of block this is
/// lives in the [`Row`] variant carrying it, never here.
#[derive(Clone, Debug)]
pub struct Fold {
    /// 1-based number among folds of the same kind (thought #3).
    pub n: usize,
    /// The full body, kept verbatim.
    pub body: String,
    pub expanded: bool,
    /// How long the model spent inside this block — measured from the
    /// ticks that elapsed between the first delta and the fold. `None`
    /// when no task was running to keep time.
    pub duration: Option<Duration>,
}

impl Fold {
    pub fn lines(&self) -> usize {
        self.body.lines().count().max(1)
    }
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
    pub draft: Option<String>,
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

/// The running task and the usage readings. The task's `elapsed` clock is
/// what fold durations ([`Fold::duration`]) and the live thinking block's
/// label are measured against — measured time stays in the state, never
/// read from the wall at render time.
#[derive(Clone, Debug, Default)]
pub struct Status {
    /// Mirrors the last `Row::Task` — both are written together, in
    /// `TaskBegin`, and nowhere else.
    pub task: Option<Task>,
    /// Usage of the latest request (live while it streams). Also the
    /// bar's context reading: what the model just read is the best
    /// estimate of what the next request will carry.
    pub turn: Usage,
    /// Usage accumulated across the session. Not a bar segment of its
    /// own — the cache hit rate is computed over it.
    pub total: Usage,
    /// The usage of the request currently in flight, if there is one.
    /// Folded into `total` exactly once, by the `Done` that ends it.
    /// `None` means "no request is in flight" — a `Done` in that state
    /// adds nothing.
    pub pending: Option<Usage>,
    /// The pane's high-water mark this task: the most live rows (think
    /// tail, streaming partial) it has shown above the input block. The
    /// pane pads to it, so within a task the pane only ever grows — a
    /// fold swaps tail rows for blank padding and the status bar keeps
    /// its row (a bar that walks up and down as thoughts fold and
    /// restream reads as breakage). Kept through idle for the same
    /// reason; the next task starts tight.
    pub pane_floor: usize,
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
pub struct Task {
    pub text: String,
    pub elapsed: Duration,
}

/// Where the review overlay looks. One enum for what used to be a
/// `scroll: u16` plus a `follow: bool` that had to agree by hand:
/// `Tail` *is* "following", `Up(n)` *is* "n rows off the bottom", and the
/// impossible combinations no longer exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scroll {
    /// Pinned to the bottom: new content arrives into view.
    Tail,
    /// Lifted `n` rendered rows off the bottom; clamped against the
    /// content at render time, so `Up(u16::MAX)` means "top".
    Up(u16),
}

impl Scroll {
    pub const TOP: Scroll = Scroll::Up(u16::MAX);

    /// Named for what the update tests assert; the enum makes it a fact
    /// rather than a flag to maintain.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_tail(&self) -> bool {
        matches!(self, Self::Tail)
    }

    /// Rendered-rows offset from the bottom (0 at the tail).
    pub fn offset(&self) -> usize {
        match self {
            Self::Tail => 0,
            Self::Up(n) => *n as usize,
        }
    }

    /// Lift `n` rows off the bottom; any lift stops following.
    pub fn lift(&self, n: u16) -> Self {
        Self::Up(
            self.offset()
                .saturating_add(n as usize)
                .min(u16::MAX as usize) as u16,
        )
    }

    /// Sink `n` rows toward the bottom; reaching it resumes following.
    pub fn sink(&self, n: u16) -> Self {
        match self.offset().saturating_sub(n as usize) {
            0 => Self::Tail,
            n => Self::Up(n as u16),
        }
    }
}

/// The application state — the single source of truth the view renders.
#[derive(Clone, Debug)]
pub struct App {
    pub mode: Mode,
    pub rows: Vec<Row>,
    /// Partial streamed line, shown live as the last transcript row.
    pub partial: String,
    /// Reasoning arriving now, folded away until `ThinkEnd`.
    pub think_buf: String,
    /// The task clock's reading when the current reasoning block opened —
    /// the anchor `duration` is measured against. Set by the first delta
    /// of a block, taken by the fold that closes it.
    think_start: Option<Duration>,
    pub input: Input,
    pub status: Status,
    /// Static session facts for the bar (see [`Info`]).
    pub info: Info,
    /// Ctrl-C was sent to the running agent; a second one exits.
    pub cancel_sent: bool,
    pub quit: bool,
    /// Where the review overlay looks (see [`Scroll`]). The REPL itself
    /// never scrolls — its transcript lives in the terminal's scrollback.
    pub scroll: Scroll,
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
        }
    }
}

impl App {
    pub fn new() -> Self {
        Self {
            mode: Mode::Input,
            rows: vec![],
            partial: String::new(),
            think_buf: String::new(),
            think_start: None,
            input: Input::default(),
            status: Status::default(),
            info: Info::default(),
            cancel_sent: false,
            quit: false,
            scroll: Scroll::Tail,
            completion: None,
        }
    }

    pub fn working(&self) -> bool {
        self.status.task.is_some()
    }

    /// Land finished lines of streamed text; the partial tail stays live.
    pub fn push_text(&mut self, t: &str) {
        self.partial.push_str(t);
        while let Some(i) = self.partial.find('\n') {
            let line: String = self.partial.drain(..=i).collect();
            self.rows
                .push(Row::Line(line.trim_end_matches('\n').to_string()));
        }
        self.raise_floor();
    }

    /// Flush the partial line into the transcript.
    pub fn flush_partial(&mut self) {
        if !self.partial.is_empty() {
            let line = std::mem::take(&mut self.partial);
            self.rows.push(Row::Line(line));
        }
    }

    /// Reasoning delta in; the first delta of a block anchors the clock.
    pub fn push_think(&mut self, t: &str) {
        if self.think_buf.is_empty() {
            self.think_start = self.status.task.as_ref().map(|t| t.elapsed);
        }
        self.think_buf.push_str(t);
        self.raise_floor();
    }

    /// Live rows above the input block right now: the think block's head
    /// plus its shown tail ([`THINK_TAIL_SHOWN`]), and the streaming
    /// partial when one is in flight. The same arithmetic
    /// [`crate::ui::tui::view`] renders — kept beside it in the model so the
    /// floor the pane pads to can never drift from what it shows.
    fn live_rows(&self) -> usize {
        let mut n = 0;
        if !self.think_buf.is_empty() {
            n += 1 + self.think_buf.lines().count().min(THINK_TAIL_SHOWN);
        }
        if !self.partial.is_empty() {
            n += 1;
        }
        n
    }

    /// Record [`live_rows`] in the floor if it is a new peak (see
    /// [`Status::pane_floor`]).
    fn raise_floor(&mut self) {
        self.status.pane_floor = self.status.pane_floor.max(self.live_rows());
    }

    /// How long the in-flight reasoning block has been running, against
    /// the same task clock [`Fold::duration`] is measured with.
    pub fn thinking_for(&self) -> Option<Duration> {
        match (self.think_start, self.status.task.as_ref()) {
            (Some(start), Some(t)) if t.elapsed >= start => Some(t.elapsed - start),
            _ => None,
        }
    }

    /// 1-based number the next fold of one kind will carry — counted over
    /// the rows themselves, so it can never drift from what was rendered.
    /// Also the number the *live* reasoning block previews.
    pub fn next_thought_n(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| matches!(r, Row::Thought(_)))
            .count()
            + 1
    }

    fn next_tool_n(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| matches!(r, Row::Tool { .. }))
            .count()
            + 1
    }

    /// Fold the reasoning accumulated so far into a marker row. Interrupted
    /// thinking folds too — nothing reasoned is lost.
    pub fn fold_thought(&mut self) {
        if self.think_buf.is_empty() {
            return;
        }
        self.flush_partial();
        let body = std::mem::take(&mut self.think_buf);
        let n = self.next_thought_n();
        let duration = match (self.think_start.take(), self.status.task.as_ref()) {
            (Some(start), Some(t)) if t.elapsed >= start => Some(t.elapsed - start),
            _ => None,
        };
        self.rows.push(Row::Thought(Fold {
            n,
            body,
            expanded: false,
            duration,
        }));
    }

    /// Fold a tool call's output into a header row plus a tail.
    pub fn fold_tool(&mut self, head: String, output: String) {
        self.flush_partial();
        self.fold_thought();
        let n = self.next_tool_n();
        self.rows.push(Row::Tool {
            head,
            fold: Fold {
                n,
                body: output,
                expanded: false,
                duration: None,
            },
        });
    }

    /// Ctrl-O's ratchet: open every fold that is still closed.
    pub fn expand_all(&mut self) {
        for f in self.rows.iter_mut().filter_map(|r| match r {
            Row::Thought(f) => Some(f),
            Row::Tool { fold, .. } => Some(fold),
            _ => None,
        }) {
            f.expanded = true;
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn closed_folds(&self) -> usize {
        self.rows
            .iter()
            .filter_map(|r| match r {
                Row::Thought(f) | Row::Tool { fold: f, .. } => Some(f),
                _ => None,
            })
            .filter(|f| !f.expanded)
            .count()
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
    fn scroll_cannot_encode_the_impossible() {
        assert!(Scroll::Tail.is_tail());
        assert_eq!(Scroll::Tail.offset(), 0);
        // lifting leaves the tail; sinking back resumes it
        let up = Scroll::Tail.lift(10);
        assert_eq!(up, Scroll::Up(10));
        assert!(!up.is_tail());
        assert_eq!(up.sink(3), Scroll::Up(7));
        assert_eq!(up.sink(10), Scroll::Tail);
        // sinking at the tail stays the tail; lift saturates
        assert_eq!(Scroll::Tail.sink(5), Scroll::Tail);
        assert_eq!(Scroll::Up(u16::MAX).lift(1), Scroll::Up(u16::MAX));
    }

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

    /// A reasoning block is measured from its *first* delta: the later
    /// deltas of the same block ride on the clock it opened.
    #[test]
    fn a_second_thought_delta_keeps_the_clock_the_block_started() {
        let mut a = App::new();
        a.status.task = Some(Task {
            text: "t".into(),
            elapsed: Duration::from_secs(5),
        });
        a.push_think("first");
        // the task clock moves on
        a.status.task.as_mut().unwrap().elapsed += Duration::from_secs(4);
        a.push_think(" second");
        a.fold_thought();
        match a.rows.last() {
            Some(Row::Thought(fold)) => {
                assert_eq!(fold.body, "first second", "both deltas are in the fold");
                assert_eq!(
                    fold.duration,
                    Some(Duration::from_secs(4)),
                    "measured from the first delta"
                );
            }
            other => panic!("expected a thought row, got {other:?}"),
        }
    }

    /// The clock a thought is measured against is the task's — so a
    /// thought with no task has no clock, and a new task (whose clock
    /// starts at zero) leaves the open block without one.
    #[test]
    fn a_thought_with_no_task_has_no_clock() {
        let mut a = App::new();
        a.push_think("thinking");
        assert_eq!(a.thinking_for(), None, "no task, no clock");

        let mut b = App::new();
        b.status.task = Some(Task {
            text: "t".into(),
            elapsed: Duration::from_secs(5),
        });
        b.push_think("thinking");
        assert_eq!(
            b.thinking_for(),
            Some(Duration::ZERO),
            "the block just opened"
        );
        // a new task restarts the clock under the open block
        b.status.task = Some(Task {
            text: "next".into(),
            elapsed: Duration::ZERO,
        });
        assert_eq!(
            b.thinking_for(),
            None,
            "the new task's clock is behind the block's anchor"
        );
    }

    /// The default app is a fresh app: the input mode, no rows, no menu.
    #[test]
    fn a_default_app_is_a_fresh_app() {
        let a: App = App::default();
        assert_eq!(a.mode, Mode::Input);
        assert!(a.rows.is_empty(), "no rows yet: {:?}", a.rows);
        assert!(a.completion.is_none(), "no menu yet");
        assert!(!a.quit, "not quitting yet");
    }
}
