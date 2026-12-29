//! The palette belongs here. Views choose roles, including for selected text.
use ratatui::style::{Color, Modifier, Style};
use std::{io::IsTerminal, sync::LazyLock};

pub(super) const SELECTED: &str = "▸";
pub(super) const PROMPT: &str = "❯ ";
pub(super) const RULE: &str = "─";
pub(super) const SEPARATOR: &str = " · ";
pub(super) const INDENT: usize = 2;
pub(super) const MENU_ROWS: usize = 6;
pub(super) const QUOTE: &str = "│ ";
pub(super) const BULLET: &str = "• ";

pub(super) static THEME: LazyLock<Theme> = LazyLock::new(|| {
    let color = std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal();
    let light =
        std::env::var("COLORFGBG").is_ok_and(|v| matches!(v.rsplit(';').next(), Some("7" | "15")));
    Theme::new(color, light)
});

// Keep the source palette's ANSI slot names. Dracula's blue is lavender,
// and its purple is pink. The foreground matches white. The native cursor
// remains under the terminal's control.
struct Palette {
    black: Color,
    red: Color,
    green: Color,
    yellow: Color,
    blue: Color,
    purple: Color,
    cyan: Color,
    white: Color,
}

const DRACULA: Palette = Palette {
    black: Color::from_u32(0x21222C),
    red: Color::from_u32(0xFF5555),
    green: Color::from_u32(0x50FA7B),
    yellow: Color::from_u32(0xF1FA8C),
    blue: Color::from_u32(0xBD93F9),
    purple: Color::from_u32(0xFF79C6),
    cyan: Color::from_u32(0x8BE9FD),
    white: Color::from_u32(0xF8F8F2),
};
const BRIGHT: Palette = Palette {
    black: Color::from_u32(0x6272A4),
    red: Color::from_u32(0xFF6E6E),
    green: Color::from_u32(0x69FF94),
    yellow: Color::from_u32(0xFFFFA5),
    blue: Color::from_u32(0xD6ACFF),
    purple: Color::from_u32(0xFF92DF),
    cyan: Color::from_u32(0xA4FFFF),
    white: Color::from_u32(0xFFFFFF),
};
const BACKGROUND: Color = Color::from_u32(0x282A36);
const SELECTION: Color = Color::from_u32(0x44475A);
// Bright black is reserved for rules. Even small, quiet text needs contrast.
const SECONDARY: Color = Color::from_u32(0xB6BBCE);
const MUTED: Color = Color::from_u32(0x929AB8);

pub(super) struct Theme {
    pub canvas: Style,
    pub text: Style,
    pub strong: Style,
    pub secondary: Style,
    pub muted: Style,
    pub divider: Style,
    pub user: Style,
    pub input: Style,
    pub prompt: Style,
    pub code_block: Style,
    pub code: Style,
    pub read: Style,
    pub search: Style,
    pub edit: Style,
    pub added: Style,
    pub removed: Style,
    pub accent: Style,
    pub focus: Style,
    pub active: Style,
    pub warning: Style,
    pub error: Style,
    pub selection: Style,
    pub user_selection: Style,
}

impl Theme {
    pub(super) fn new(color: bool, light: bool) -> Self {
        let base = Style::default();
        let dark = color && !light;
        let text = if dark { base.fg(DRACULA.white) } else { base };
        let strong = if dark { base.fg(BRIGHT.white) } else { base }.add_modifier(Modifier::BOLD);
        let tint = |ink, pale| {
            if color {
                base.fg(if light { Color::from_u32(pale) } else { ink })
            } else {
                base
            }
        };
        let quiet = |ink, pale| {
            if color {
                tint(ink, pale)
            } else {
                base.add_modifier(Modifier::DIM)
            }
        };
        let surface = |ink, pale| {
            if dark {
                text.bg(ink)
            } else if color {
                base.fg(Color::from_u32(0x101522)).bg(Color::from_u32(pale))
            } else {
                base
            }
        };
        let input = surface(SELECTION, 0xEAF2FF);
        let prompt = tint(BRIGHT.blue, 0x1A549E).add_modifier(Modifier::BOLD);
        let active = tint(DRACULA.yellow, 0x82500A);
        let selection = if dark {
            text.bg(SELECTION)
        } else {
            base.add_modifier(Modifier::REVERSED)
        };
        Self {
            canvas: if dark { text.bg(BACKGROUND) } else { base },
            text,
            strong,
            secondary: quiet(SECONDARY, 0x546074),
            muted: quiet(MUTED, 0x657082),
            divider: quiet(BRIGHT.black, 0x657082),
            user: if color { input } else { strong },
            input,
            prompt,
            code_block: surface(DRACULA.black, 0xF1F3F6),
            code: tint(DRACULA.cyan, 0x1A549E),
            read: tint(DRACULA.cyan, 0x086F66),
            search: tint(DRACULA.blue, 0x6D43A5),
            edit: tint(DRACULA.purple, 0xA22B71),
            added: tint(DRACULA.green, 0x116838),
            removed: tint(DRACULA.red, 0xB32A37),
            accent: tint(DRACULA.blue, 0x1A549E),
            focus: prompt.add_modifier(Modifier::UNDERLINED),
            active,
            warning: active.add_modifier(Modifier::BOLD),
            error: tint(BRIGHT.red, 0xB32A37).add_modifier(Modifier::BOLD),
            selection,
            // The message already uses the regular selection background.
            user_selection: if dark {
                base.fg(BACKGROUND).bg(BRIGHT.blue)
            } else {
                selection
            },
        }
    }

    pub(super) fn tool(&self, name: &str) -> Style {
        match name {
            "Read" => self.read,
            "Grep" | "Glob" => self.search,
            "Edit" => self.edit,
            _ => self.secondary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dracula_roles_use_the_requested_swatches() {
        let t = Theme::new(true, false);
        for (style, rgb) in [
            (t.text, 0xF8F8F2),
            (t.strong, 0xFFFFFF),
            (t.secondary, 0xB6BBCE),
            (t.muted, 0x929AB8),
            (t.divider, 0x6272A4),
            (t.code, 0x8BE9FD),
            (t.tool("Read"), 0x8BE9FD),
            (t.tool("Grep"), 0xBD93F9),
            (t.tool("Glob"), 0xBD93F9),
            (t.tool("Edit"), 0xFF79C6),
            (t.added, 0x50FA7B),
            (t.removed, 0xFF5555),
            (t.error, 0xFF6E6E),
            (t.active, 0xF1FA8C),
            (t.warning, 0xF1FA8C),
            (t.focus, 0xD6ACFF),
            (t.prompt, 0xD6ACFF),
        ] {
            assert_eq!(style.fg, Some(Color::from_u32(rgb)));
            assert!(style.bg.is_none());
        }
        for (style, rgb) in [
            (t.canvas, 0x282A36),
            (t.user, 0x44475A),
            (t.input, 0x44475A),
            (t.code_block, 0x21222C),
            (t.selection, 0x44475A),
            (t.user_selection, 0xD6ACFF),
        ] {
            assert_eq!(style.bg, Some(Color::from_u32(rgb)));
        }
        assert_eq!(t.user_selection.fg, t.canvas.bg);
        assert!(t.focus.add_modifier.contains(Modifier::UNDERLINED));
    }

    #[test]
    fn text_contrast_is_at_least_four_and_a_half_on_dracula_surfaces() {
        fn luminance(color: Color) -> f64 {
            let Color::Rgb(r, g, b) = color else {
                panic!("expected an RGB color")
            };
            let linear = |n: u8| {
                let v = f64::from(n) / 255.;
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
        }
        let t = Theme::new(true, false);
        for style in [
            t.text,
            t.strong,
            t.secondary,
            t.muted,
            t.user,
            t.input,
            t.input.patch(t.prompt),
            t.code_block,
            t.code,
            t.read,
            t.search,
            t.edit,
            t.added,
            t.removed,
            t.accent,
            t.focus,
            t.active,
            t.warning,
            t.error,
            t.selection,
            t.user_selection,
        ] {
            let fg = luminance(style.fg.unwrap());
            let bg = luminance(style.bg.or(t.canvas.bg).unwrap());
            assert!(
                (fg.max(bg) + 0.05) / (fg.min(bg) + 0.05) >= 4.5,
                "{style:?}"
            );
        }
    }

    #[test]
    fn only_dark_color_mode_replaces_the_terminal_background() {
        for light in [false, true] {
            for color in [false, true] {
                let t = Theme::new(color, light);
                assert_eq!(t.canvas.bg.is_some(), color && !light);
                assert!(t.strong.add_modifier.contains(Modifier::BOLD));
                for s in [t.user, t.input, t.code_block] {
                    assert_eq!(s.bg.is_some(), color);
                    assert_eq!(s.fg.is_some(), color);
                }
                if color {
                    assert_eq!(t.user.bg, t.input.bg);
                    assert_ne!(t.code_block.bg, t.input.bg);
                    assert_ne!(t.added, t.removed);
                    assert_ne!(t.code, t.edit);
                    assert_ne!(t.secondary, t.muted);
                    assert!(!t.user.add_modifier.contains(Modifier::BOLD));
                } else {
                    for s in [
                        t.canvas,
                        t.text,
                        t.strong,
                        t.secondary,
                        t.muted,
                        t.divider,
                        t.code,
                        t.read,
                        t.search,
                        t.edit,
                        t.added,
                        t.removed,
                        t.accent,
                        t.focus,
                        t.prompt,
                        t.active,
                        t.warning,
                        t.error,
                        t.selection,
                        t.user_selection,
                    ] {
                        assert!(s.bg.is_none() && s.fg.is_none());
                    }
                    assert_eq!(t.user, t.strong);
                    assert!(t.muted.add_modifier.contains(Modifier::DIM));
                    assert!(t.selection.add_modifier.contains(Modifier::REVERSED));
                }
            }
        }
    }
}
