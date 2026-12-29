//! Jingwei owns a single alternate screen for both conversation and Trace.
//! Ratatui diffs successive buffers, including the in-progress Markdown line.
use super::{
    model::{App, Mode},
    theme::{Theme, THEME},
    trace, view,
};
use crossterm::{
    cursor::Show,
    event::{
        DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
    },
    terminal::{
        BeginSynchronizedUpdate, EndSynchronizedUpdate, EnterAlternateScreen, LeaveAlternateScreen,
    },
};
use ratatui::{
    backend::CrosstermBackend,
    text::{Line, Text},
    Terminal,
};
use std::io;

pub(super) struct Screen {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
    _restore: RestoreTerminal,
}

impl Screen {
    pub(super) fn new() -> io::Result<Self> {
        let restore = enter()?;
        let terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
        Ok(Self {
            terminal,
            _restore: restore,
        })
    }

    pub(super) fn draw(&mut self, app: &mut App, trace_dirty: bool) -> io::Result<()> {
        if app.mode == Mode::Trace && !trace_dirty {
            return Ok(());
        }
        crossterm::execute!(io::stdout(), BeginSynchronizedUpdate)?;
        let result = self.terminal.draw(|frame| render(app, frame));
        let close = crossterm::execute!(io::stdout(), EndSynchronizedUpdate);
        result?;
        close
    }
}

fn render(app: &mut App, frame: &mut ratatui::Frame<'_>) {
    let area = frame.area();
    if area.is_empty() {
        return;
    }
    let lines = if app.mode == Mode::Trace {
        trace::render(app, area.width, area.height)
    } else {
        let pane = view::frame(app, area.width, area.height);
        if let Some(c) = pane.cursor {
            frame.set_cursor_position((c.col, c.row));
        }
        pane.lines
    };
    frame.render_widget(screen_text(lines, &THEME), area);
}

fn screen_text(mut lines: Vec<Line<'static>>, theme: &Theme) -> Text<'static> {
    // Ratatui skips zero-width lines. Paint blank rows inside code fences
    // without putting extra characters in the selection or copy buffer.
    for line in &mut lines {
        if line.style.bg.is_some() && line.spans.is_empty() {
            line.push_span(" ");
        }
    }
    Text::from(lines).style(theme.canvas)
}

struct RestoreTerminal;
fn restore_modes() {
    let _ = crossterm::execute!(
        io::stdout(),
        EndSynchronizedUpdate,
        DisableMouseCapture,
        DisableBracketedPaste,
        PopKeyboardEnhancementFlags,
        LeaveAlternateScreen,
        Show
    );
    let _ = crossterm::terminal::disable_raw_mode();
}
impl Drop for RestoreTerminal {
    fn drop(&mut self) {
        restore_modes();
    }
}

fn enter() -> io::Result<RestoreTerminal> {
    crossterm::terminal::enable_raw_mode()?;
    let restore = RestoreTerminal;
    #[cfg(panic = "abort")]
    {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if crossterm::terminal::is_raw_mode_enabled().unwrap_or(false) {
                restore_modes();
            }
            previous(info)
        }));
    }
    crossterm::execute!(
        io::stdout(),
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste,
        PushKeyboardEnhancementFlags(keyboard_flags())
    )?;
    Ok(restore)
}

// Keep IME commits as plain UTF-8. REPORT_ALL_KEYS_AS_ESCAPE_CODES would
// put their text in a field which the terminal reader cannot decode.
fn keyboard_flags() -> KeyboardEnhancementFlags {
    KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::{
        tui::update::{update, Ev},
        Msg,
    };
    use ratatui::{backend::TestBackend, layout::Position};

    #[test]
    fn dracula_paints_the_canvas_and_the_full_width_of_wrapped_code_and_blank_lines() {
        use crate::ui::tui::markdown;
        use ratatui::{buffer::Buffer, layout::Rect, widgets::Widget};
        let t = Theme::new(true, false);
        let mut lines = vec![Line::default(), Line::from("Trace")];
        markdown::render("```ts\n0123456789\n\nlet a\n```\nTitle", 8, &t, &mut lines);
        let area = Rect::new(0, 0, 8, 10);
        let mut buf = Buffer::empty(area);
        screen_text(lines, &t).render(area, &mut buf);
        for y in 0..area.height {
            let style = if (2..=7).contains(&y) {
                t.code_block
            } else {
                t.canvas
            };
            for x in 0..area.width {
                assert_eq!(buf[(x, y)].bg, style.bg.unwrap(), "cell {x}, {y}");
            }
        }
        assert_eq!(buf[(0, 1)].fg, t.text.fg.unwrap());
        assert_eq!(buf[(0, 2)].fg, t.muted.fg.unwrap());
        assert_eq!(buf[(0, 3)].fg, t.text.fg.unwrap());
        assert_eq!(buf[(0, 4)].symbol(), "8");
        assert_eq!(buf[(0, 5)].symbol(), " ");
        assert_eq!(buf[(0, 8)].symbol(), "T");
    }

    #[test]
    fn the_text_stays_plain_utf8_so_an_ime_can_type() {
        assert!(
            !keyboard_flags().contains(KeyboardEnhancementFlags::REPORT_ALL_KEYS_AS_ESCAPE_CODES)
        );
    }

    #[test]
    fn cjk_caret_and_transcript_survive_resize_and_trace() {
        let mut app = App::new();
        update(&mut app, Ev::Msg(Msg::Banner("visible".into())));
        update(&mut app, Ev::Paste("精卫 fill".into()));
        let mut term = Terminal::new(TestBackend::new(40, 24)).unwrap();
        term.draw(|f| render(&mut app, f)).unwrap();
        let buf = term.backend().buffer();
        for (x, s) in [(2, "精"), (4, "卫"), (7, "f"), (11, " ")] {
            assert_eq!(buf[(x, 21)].symbol(), s);
        }
        assert_eq!(term.get_cursor_position().unwrap(), Position::new(11, 21));
        app.mode = Mode::Trace;
        term.draw(|f| render(&mut app, f)).unwrap();
        assert_eq!(term.backend().buffer()[(0, 0)].symbol(), "T");
        app.mode = Mode::Conversation;
        for h in [1, 3, 10, 24] {
            term.backend_mut().resize(40, h);
            term.draw(|f| render(&mut app, f)).unwrap();
            let caret = term.get_cursor_position().unwrap();
            assert_eq!(caret, Position::new(11, h.saturating_sub(3)));
            if h > 5 {
                assert_eq!(term.backend().buffer()[(0, h - 6)].symbol(), "v");
            }
        }
    }
}
