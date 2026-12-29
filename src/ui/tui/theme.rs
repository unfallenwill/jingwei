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

// The terminal event loop runs on a single thread. No preference is persisted.
thread_local! {
    static CURRENT: std::cell::Cell<&'static Theme> = std::cell::Cell::new(resolve("auto"));
    static CHINESE: std::cell::Cell<bool> = std::cell::Cell::new(system_chinese());
}

fn system_chinese() -> bool {
    !cfg!(test)
        && ["LC_ALL", "LC_MESSAGES", "LANG"]
            .iter()
            .find_map(|name| std::env::var(name).ok().filter(|s| !s.is_empty()))
            .is_some_and(|s| {
                s.split(['_', '-', '.'])
                    .next()
                    .unwrap_or("")
                    .eq_ignore_ascii_case("zh")
            })
}

pub(super) fn tr<'a>(en: &'a str, zh: &'a str) -> &'a str {
    if CHINESE.get() {
        zh
    } else {
        en
    }
}
pub(super) fn language(value: &str) -> bool {
    CHINESE.set(match value {
        "auto" => system_chinese(),
        "zh-CN" => true,
        "en" => false,
        _ => return false,
    });
    true
}
pub(super) fn palette(value: &str) -> bool {
    if !matches!(value, "auto" | "ink" | "paper" | "terminal") {
        return false;
    }
    CURRENT.set(resolve(value));
    true
}

fn resolve(value: &str) -> &'static Theme {
    static INK: LazyLock<Theme> = LazyLock::new(|| Theme::new(true, false));
    static PAPER: LazyLock<Theme> = LazyLock::new(|| Theme::new(true, true));
    static PLAIN: LazyLock<Theme> = LazyLock::new(|| Theme::new(false, false));
    static NATIVE: LazyLock<Theme> = LazyLock::new(|| {
        let mut t = Theme::new(false, false);
        t.active = t.active.fg(Color::Cyan);
        t.accent = t.active;
        t.prompt = t.strong.fg(Color::Cyan);
        t.focus = t.prompt.add_modifier(Modifier::UNDERLINED);
        t.warning = t.strong.fg(Color::Yellow);
        t.error = t.strong.fg(Color::Red);
        t.added = t.text.fg(Color::Green);
        t.removed = t.text.fg(Color::Red);
        t
    });
    if std::env::var_os("NO_COLOR").is_some() || !std::io::stdout().is_terminal() {
        return &PLAIN;
    }
    match value {
        "terminal" => &NATIVE,
        "paper" => &PAPER,
        "auto"
            if std::env::var("COLORFGBG")
                .is_ok_and(|v| matches!(v.rsplit(';').next(), Some("7" | "15"))) =>
        {
            &PAPER
        }
        _ => &INK,
    }
}
pub(super) fn theme() -> &'static Theme {
    CURRENT.get()
}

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
        let ink = |dark, day| Color::from_u32(if light { day } else { dark });
        let tint = |dark, day| if color { base.fg(ink(dark, day)) } else { base };
        let quiet = |dark, day| {
            if color {
                tint(dark, day)
            } else {
                base.add_modifier(Modifier::DIM)
            }
        };
        let text = tint(0xD5DADC, 0x30383B);
        let strong = tint(0xEFF3F4, 0x192326).add_modifier(Modifier::BOLD);
        let surface = |dark, day| if color { text.bg(ink(dark, day)) } else { base };
        let canvas = surface(0x15191C, 0xF8F7F3);
        let input = surface(0x22292D, 0xECEDE9);
        let accent = tint(0x67C4BE, 0x087B75);
        let prompt = accent.add_modifier(Modifier::BOLD);
        let selection = if color {
            input
        } else {
            base.add_modifier(Modifier::REVERSED)
        };
        Self {
            text,
            strong,
            canvas,
            input,
            accent,
            prompt,
            selection,
            secondary: quiet(0xA4ADB2, 0x566368),
            muted: quiet(0x879399, 0x667479),
            divider: quiet(0x41535A, 0xACB9BD),
            user: if color { input } else { strong },
            code_block: surface(0x101518, 0xE9F1F2),
            code: tint(0x93BDCF, 0x346B85),
            added: tint(0x91C49B, 0x34734A),
            removed: tint(0xE98270, 0xB44232),
            focus: prompt.add_modifier(Modifier::UNDERLINED),
            active: accent,
            warning: tint(0xDDB878, 0x896019).add_modifier(Modifier::BOLD),
            error: tint(0xE98270, 0xB44232).add_modifier(Modifier::BOLD),
            user_selection: if color {
                base.fg(canvas.bg.unwrap()).bg(accent.fg.unwrap())
            } else {
                selection
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_contrast_is_at_least_four_and_a_half_on_ink_surfaces() {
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
    fn color_mode_replaces_the_terminal_background() {
        for light in [false, true] {
            for color in [false, true] {
                let t = Theme::new(color, light);
                assert_eq!(t.canvas.bg.is_some(), color);
                assert!(t.strong.add_modifier.contains(Modifier::BOLD));
                for s in [t.user, t.input, t.code_block] {
                    assert_eq!(s.bg.is_some(), color);
                    assert_eq!(s.fg.is_some(), color);
                }
                if color {
                    assert_eq!(t.user.bg, t.input.bg);
                    assert_ne!(t.code_block.bg, t.input.bg);
                    assert_ne!(t.added, t.removed);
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
