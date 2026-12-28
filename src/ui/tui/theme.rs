//! The terminal owns the palette. Emphasis and labels survive NO_COLOR.
use ratatui::style::{Color, Modifier, Style};
use std::{io::IsTerminal, sync::LazyLock};

pub(super) const PROMPT: &str = "❯ ";
pub(super) fn prompt_w() -> usize {
    crate::ui::disp_width(PROMPT)
}
pub(super) const SELECTED: &str = "▸ ";
pub(super) const ACTIVITY: &str = "◐";
pub(super) const RULE: &str = "─";
pub(super) const SEPARATOR: &str = " · ";
pub(super) const INDENT: usize = 2;
pub(super) const PREVIEW_LINES: usize = 4;
pub(super) const MENU_ROWS: usize = 6;
pub(super) const QUOTE: &str = "│ ";
pub(super) const BULLET: &str = "• ";

pub(super) static THEME: LazyLock<Theme> = LazyLock::new(|| {
    Theme::new(std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal())
});

pub(super) struct Theme {
    pub text: Style,
    pub strong: Style,
    pub muted: Style,
    pub subtle: Style,
    pub accent: Style,
    pub active: Style,
    pub warning: Style,
    pub error: Style,
}
impl Theme {
    pub(super) fn new(color: bool) -> Self {
        let text = Style::default();
        let strong = text.add_modifier(Modifier::BOLD);
        let muted = text.add_modifier(Modifier::DIM);
        let highlight = |fg| if color { strong.fg(fg) } else { strong };
        Self {
            text,
            strong,
            muted,
            subtle: muted,
            accent: highlight(Color::Blue),
            active: if color { text.fg(Color::Yellow) } else { text },
            warning: highlight(Color::Yellow),
            error: highlight(Color::Red),
        }
    }
}

#[test]
fn semantic_roles_do_not_depend_on_a_background() {
    let t = Theme::new(true);
    assert_eq!(t.accent.fg, Some(Color::Blue));
    assert_eq!(t.active.fg, Some(Color::Yellow));
    assert_eq!(t.warning.fg, Some(Color::Yellow));
    assert_eq!(t.error.fg, Some(Color::Red));
    for color in [false, true] {
        let t = Theme::new(color);
        for s in [
            t.text, t.strong, t.muted, t.subtle, t.accent, t.active, t.warning, t.error,
        ] {
            assert!(s.bg.is_none());
            if !color {
                assert!(s.fg.is_none());
            }
        }
        assert_eq!(t.text, Style::default());
        assert!(t.strong.add_modifier.contains(Modifier::BOLD));
        assert!(t.muted.add_modifier.contains(Modifier::DIM));
    }
}

#[test]
fn prompt_occupies_the_shared_indent() {
    assert_eq!(prompt_w(), INDENT);
}
