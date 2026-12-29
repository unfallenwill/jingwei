//! The terminal supplies the normal foreground and background. Only user
//! surfaces set both colors together so that text stays readable.
use ratatui::style::{Color, Modifier, Style};
use std::{io::IsTerminal, sync::LazyLock};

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
    let color = std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal();
    let light =
        std::env::var("COLORFGBG").is_ok_and(|v| matches!(v.rsplit(';').next(), Some("7" | "15")));
    Theme::new(color, light)
});

pub(super) struct Theme {
    pub text: Style,
    pub strong: Style,
    pub muted: Style,
    pub subtle: Style,
    pub user: Style,
    pub input: Style,
    pub code: Style,
    pub added: Style,
    pub removed: Style,
    pub accent: Style,
    pub active: Style,
    pub warning: Style,
    pub error: Style,
}
impl Theme {
    pub(super) fn new(color: bool, light: bool) -> Self {
        let text = Style::default();
        let bold = Modifier::BOLD;
        let strong = text.add_modifier(bold);
        let dim = text.add_modifier(Modifier::DIM);
        let tint = |dark, pale| {
            if color {
                text.fg(if light { pale } else { dark })
            } else {
                text
            }
        };
        use Color::Rgb;
        let surface = |dark, pale| {
            if color {
                tint(Rgb(244, 246, 251), Rgb(16, 21, 34)).bg(if light { pale } else { dark })
            } else {
                text
            }
        };
        let blue = tint(Rgb(157, 197, 255), Rgb(26, 84, 158));
        let amber = tint(Rgb(239, 191, 124), Rgb(130, 80, 10));
        let red = tint(Rgb(255, 150, 150), Rgb(179, 42, 55));
        Self {
            text,
            strong,
            muted: if color {
                tint(Rgb(153, 163, 179), Rgb(84, 96, 116))
            } else {
                dim
            },
            subtle: if color {
                tint(Rgb(132, 142, 159), Rgb(101, 112, 130))
            } else {
                dim
            },
            user: if color {
                surface(Rgb(30, 41, 57), Rgb(234, 242, 255))
            } else {
                strong
            },
            input: surface(Rgb(34, 38, 46), Rgb(241, 243, 246)),
            code: blue,
            added: tint(Rgb(132, 219, 169), Rgb(17, 104, 56)),
            removed: red,
            accent: blue.add_modifier(bold),
            active: amber,
            warning: amber.add_modifier(bold),
            error: red.add_modifier(bold),
        }
    }
}

#[test]
fn only_user_surfaces_set_paired_foreground_and_background_colors() {
    for light in [false, true] {
        for color in [false, true] {
            let t = Theme::new(color, light);
            for s in [t.user, t.input] {
                assert_eq!(s.bg.is_some(), color);
                assert_eq!(s.fg.is_some(), color);
            }
            for s in [
                t.text, t.strong, t.muted, t.subtle, t.code, t.added, t.removed, t.accent,
                t.active, t.warning, t.error,
            ] {
                assert!(s.bg.is_none());
                if !color {
                    assert!(s.fg.is_none())
                }
            }
            if color {
                assert_ne!(t.user.bg, t.input.bg);
                assert_ne!(t.added, t.removed);
                assert_ne!(t.code, t.text);
            }
            assert!(t.strong.add_modifier.contains(Modifier::BOLD));
            if color {
                assert!(!t.user.add_modifier.contains(Modifier::BOLD));
                assert_ne!(t.muted, t.subtle);
            } else {
                assert_eq!(t.user, t.strong);
                assert!(t.muted.add_modifier.contains(Modifier::DIM));
            }
        }
    }
}
