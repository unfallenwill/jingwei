pub use jingwei::{Msg, Sev, Usage};
use std::env;
use std::io::{self, IsTerminal};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;
use unicode_segmentation::UnicodeSegmentation;

pub(crate) mod plain;
pub(crate) mod tui;
/// The prompt's gutter; [`prompt_w`] is derived, never restated.
/// Just `❯` — no name prefix, the editor pane says where it is by where it sits.
pub const PROMPT_HEAD: &str = "";
pub const PROMPT_GUTTER: &str = "❯ ";

/// Display columns the prompt occupies — computed from the strings above so
/// editing the prompt cannot silently break alignment.
pub fn prompt_w() -> usize {
    disp_width(PROMPT_HEAD) + disp_width(PROMPT_GUTTER)
}

/// The gutter a fold's body hangs from — `│ ` — shared by both frontends
/// so the block's visual grouping reads the same in the log and the TUI.
/// Structural, not chromatic: it survives NO_COLOR and DIM-blind terminals.
pub const FOLD_GUTTER: &str = "│ ";

/// Backgrounds for short, high-attention signals. Warn is honey, Err is red.
pub const WARN_BG: (u8, u8, u8) = (255, 220, 100);
pub const ERR_BG: (u8, u8, u8) = (198, 40, 40);

/// Paint a short, high-attention badge: a truecolor background with the
/// text in white (or near-black). The only place raw ANSI escape codes are
/// spelled out — the entry point's fatal errors use it before any frontend
/// exists; everything else renders through a frontend.
pub fn paint(s: &str, bg: (u8, u8, u8), white: bool) -> String {
    if color_on() {
        format!(
            "\x1b[{}m\x1b[48;2;{};{};{}m{s}\x1b[49m\x1b[39m",
            if white { 97 } else { 30 },
            bg.0,
            bg.1,
            bg.2
        )
    } else {
        s.into()
    }
}

/// The one-line marker a *folded* reasoning block shows — the one form
/// both frontends render: `▸ thought #3 · checking Cargo.toml first … +13`.
/// Content beats counts for the expand-or-skip decision, so the collapsed
/// marker previews the block's first line and names how much is hidden
/// behind it. The state glyph lives here, not in the caller.
pub fn thought_folded(n: usize, first: &str, more: usize) -> String {
    let first = first.trim();
    match (first.is_empty(), more) {
        (true, _) => format!("▸ thought #{n}"),
        (false, 0) => format!("▸ thought #{n} · {first}"),
        (false, m) => format!("▸ thought #{n} · {first} … +{m}"),
    }
}

/// Elapsed time, the way both the status bar and the fold markers read it:
/// `3s`, then `1m03s`. A shared vocabulary word, not two spellings.
pub fn elapsed_str(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 {
        format!("{s}s")
    } else {
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// Should we color at all? Honors `NO_COLOR` (the industry-standard opt-out)
/// and gates on `stderr` being a terminal — the only stream `paint` writes
/// to (the fatal-error banner in `main`). `stdout` is intentionally not in
/// the gate: this function is about one specific banner, and a tty-stderr /
/// piped-stdout layout should still paint a coloured fatal line.
pub fn color_on() -> bool {
    env::var_os("NO_COLOR").is_none() && io::stderr().is_terminal()
}

pub use crate::format::{disp_width, truncate_cols};

/// Wrap to `max` display columns, grapheme-greedy: every chunk fits, no
/// ellipsis — the review mode's ruler, where reading the whole line beats
/// keeping the row count. Empty input yields one empty chunk, so a wrapped
/// line never loses its row.
pub fn wrap_cols(s: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let mut out = vec![];
    let mut cur = String::new();
    let mut w = 0;
    for g in s.graphemes(true) {
        let gw = disp_width(g).max(1);
        if w + gw > max && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            w = 0;
        }
        cur.push_str(g);
        w += gw;
    }
    out.push(cur);
    out
}

#[derive(Clone)]
pub struct ChannelSink(UnboundedSender<Msg>);

impl ChannelSink {
    pub fn new(tx: UnboundedSender<Msg>) -> Self {
        Self(tx)
    }

    pub fn show(&self, m: Msg) {
        let _ = self.0.send(m);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::block_on;

    #[test]
    fn thought_folded_previews_content_and_counts_the_hidden() {
        assert_eq!(
            thought_folded(1, "half a thought", 0),
            "▸ thought #1 · half a thought"
        );
        assert_eq!(
            thought_folded(3, "step one", 13),
            "▸ thought #3 · step one … +13"
        );
        // an empty first line previews nothing rather than a dangling dot
        assert_eq!(thought_folded(2, "  ", 4), "▸ thought #2");
    }

    #[test]
    fn elapsed_str_reads_clock_like_a_person() {
        assert_eq!(elapsed_str(Duration::from_secs(3)), "3s");
        assert_eq!(elapsed_str(Duration::from_secs(59)), "59s");
        assert_eq!(elapsed_str(Duration::from_secs(63)), "1m03s");
    }

    #[test]
    fn prompt_w_matches_the_strings_it_is_derived_from() {
        assert_eq!(
            prompt_w(),
            disp_width(&format!("{PROMPT_HEAD}{PROMPT_GUTTER}"))
        );
    }

    #[test]
    fn truncate_cols_respects_wide_chars() {
        assert_eq!(truncate_cols("abc", 10), "abc");
        assert_eq!(truncate_cols("精卫填海", 5), "精…");
        let long = "x".repeat(80);
        let t = truncate_cols(&long, 60);
        assert!(
            t.ends_with('…') && t.chars().count() == 59,
            "cut to ~60 columns: {t}"
        );
    }

    #[test]
    fn wrap_cols_fits_every_chunk_and_keeps_empty_rows() {
        assert_eq!(
            wrap_cols("", 10),
            vec!["".to_string()],
            "an empty line keeps its row"
        );
        assert_eq!(wrap_cols("ab", 10), vec!["ab".to_string()]);
        assert_eq!(
            wrap_cols("abcd", 2),
            vec!["ab".to_string(), "cd".to_string()]
        );
        // wide chars never split across chunks
        let chunks = wrap_cols("精卫填海", 4);
        assert_eq!(chunks, vec!["精卫".to_string(), "填海".to_string()]);
        // every chunk fits, nothing is lost, and the join is the original
        let long = format!("{} 精卫 {}", "x".repeat(37), "y".repeat(41));
        let chunks = wrap_cols(&long, 20);
        assert!(chunks.iter().all(|c| disp_width(c) <= 20), "{chunks:?}");
        assert_eq!(chunks.concat(), long);
    }

    #[test]
    fn disp_width_counts_combining_marks_as_zero() {
        // e + combining acute is ONE column, not three — the ruler the caret
        // math relies on
        assert_eq!(disp_width("e\u{301}"), 1);
        assert_eq!(disp_width("精卫"), 4);
    }

    #[test]
    fn truncate_cols_never_severs_a_grapheme() {
        // cutting near "é" (e + U+0301) takes or leaves the whole grapheme — never the mark alone
        assert_eq!(truncate_cols("ab\u{301}cd", 4), "ab\u{301}…");
        assert_eq!(truncate_cols("ab\u{301}cd", 5), "ab\u{301}c…");
    }

    #[test]
    fn paint_passes_through_when_color_is_off() {
        // NO_COLOR on → strict passthrough, no escape sequences either way
        let _env = crate::test_util::env_lock();
        std::env::set_var("NO_COLOR", "1");
        let off = paint("err", ERR_BG, true);
        assert_eq!(off, "err");
        let dark = paint("warn", WARN_BG, false);
        assert_eq!(dark, "warn");
        std::env::remove_var("NO_COLOR");
    }

    #[test]
    fn channel_sink_forwards_messages_through_the_sender() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ChannelSink::new(tx);
        sink.show(Msg::Text("hi".into()));
        sink.show(Msg::Done);
        // drop the sink so the sender closes — otherwise `rx.recv().await`
        // would block forever, the test would hang, and the whole suite stalls.
        drop(sink);
        let got = block_on(async {
            let mut out = vec![];
            while let Some(m) = rx.recv().await {
                out.push(m);
            }
            out
        });
        assert!(matches!(got[0], Msg::Text(ref t) if t == "hi"));
        assert!(matches!(got.last(), Some(Msg::Done)));
    }

    #[test]
    fn usage_maps_internal_shape_and_folds_totals() {
        let v = serde_json::json!({"input_tokens": 10, "output_tokens": 0,
            "cache_read_input_tokens": 5, "cache_creation_input_tokens": 2});
        let mut u = Usage::from_value(&v);
        assert_eq!(u.context_in(), 17); // the model read all of it
        u.output = 3;
        let mut total = Usage::default();
        total.add(&u);
        total.add(&u);
        assert_eq!(
            (
                total.input,
                total.output,
                total.cache_read,
                total.cache_write
            ),
            (20, 6, 10, 4)
        );
    }

    /// Run `f` with the process's stderr attached to a pty, so that
    /// [`color_on`] — which asks whether stderr is a terminal — answers
    /// yes. The real stderr goes back afterwards, whatever `f` does.
    #[cfg(unix)]
    pub(crate) fn with_a_tty_stderr<T>(f: impl FnOnce() -> T) -> T {
        /// Puts the real stderr back when it goes out of scope — a panic
        /// in the body included.
        struct Restore {
            saved: libc::c_int,
            slave: libc::c_int,
            master: libc::c_int,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    libc::dup2(self.saved, 2);
                    libc::close(self.saved);
                    libc::close(self.slave);
                    libc::close(self.master);
                }
            }
        }
        // A pty: the master keeps it alive, the slave is what the process
        // writes to.
        let master = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
        assert!(master >= 0, "a pty could not be opened");
        assert_eq!(
            unsafe { libc::grantpt(master) },
            0,
            "the pty could not be granted"
        );
        assert_eq!(
            unsafe { libc::unlockpt(master) },
            0,
            "the pty could not be unlocked"
        );
        let name = unsafe { libc::ptsname(master) };
        assert!(!name.is_null(), "the pty has no name");
        let slave = unsafe { libc::open(name, libc::O_RDWR) };
        assert!(slave >= 0, "the pty's slave could not be opened");
        let saved = unsafe { libc::dup(2) };
        assert!(saved >= 0, "stderr could not be saved");
        unsafe { libc::dup2(slave, 2) };
        // The pty's buffer is a few KB and nobody reads it: a write to
        // fd 2 that fills it blocks the writer until the pty is put
        // back — a hang, not a failure. So the far end is drained by a
        // thread of its own, which stops when the pty goes away (the
        // read fails once the slave end is closed).
        let drain = unsafe { libc::dup(master) };
        assert!(drain >= 0, "the pty's far end could not be duplicated");
        unsafe { libc::fcntl(drain, libc::F_SETFD, libc::FD_CLOEXEC) };
        std::thread::spawn(move || {
            use std::io::Read;
            use std::os::fd::FromRawFd;
            let mut reader = unsafe { std::fs::File::from_raw_fd(drain) };
            let mut buf = [0u8; 1024];
            while let Ok(n) = reader.read(&mut buf) {
                if n == 0 {
                    break;
                }
            }
        });
        let _restore = Restore {
            saved,
            slave,
            master,
        };
        f()
    }

    /// The positive half of the color gate: with a terminal on stderr,
    /// `paint` really paints.
    #[cfg(unix)]
    #[test]
    fn paint_paints_when_stderr_is_a_terminal() {
        let _env = crate::test_util::env_lock();
        with_a_tty_stderr(|| {
            assert!(color_on(), "stderr is a terminal now");
            let painted = paint("err", ERR_BG, true);
            assert!(
                painted.contains("\x1b["),
                "the badge carries escape codes: {painted:?}"
            );
            assert!(
                painted.contains("err"),
                "and the text it badges: {painted:?}"
            );
            assert!(
                painted.contains("48;2;198;40;40"),
                "the truecolor background: {painted:?}"
            );
            // the other foreground: a badge on a light background is dark-on-dark
            let dark = paint("warn", WARN_BG, false);
            assert!(
                dark.contains("\x1b[30m"),
                "the near-black foreground: {dark:?}"
            );
            assert!(
                dark.contains("48;2;255;220;100"),
                "the warn background: {dark:?}"
            );
        });
    }
}
