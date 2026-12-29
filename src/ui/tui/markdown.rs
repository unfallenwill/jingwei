//! Conservative formatting for assistant text. Unsupported syntax stays literal.
use super::theme::{Theme, BULLET, QUOTE};
use crate::ui::{clean_line, disp_width};
use ratatui::{
    style::Style,
    text::{Line, Span},
};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthChar;

pub(super) fn render(source: &str, width: usize, t: &Theme, out: &mut Vec<Line<'static>>) {
    let mut fence = None;
    let w = width.max(1);
    for raw in clean_line(source).split('\n') {
        let body = raw.trim_start();
        let delimiter = body
            .as_bytes()
            .first()
            .copied()
            .filter(|c| matches!(c, b'`' | b'~'));
        let count = delimiter.map_or(0, |c| body.bytes().take_while(|b| *b == c).count());
        let mut literal = fence.is_some();
        let mut style = t.text;
        if let Some((ch, min)) = fence {
            if delimiter == Some(ch) && count >= min && body[count..].trim().is_empty() {
                style = t.subtle;
                fence = None;
            }
        } else if let Some(ch) = delimiter.filter(|_| count >= 3) {
            fence = Some((ch, count));
            style = t.subtle;
            literal = true;
        }
        let mut prefix = String::new();
        let mut content = raw;
        let mut quote = false;
        if !literal {
            let hashes = body.bytes().take_while(|b| *b == b'#').count();
            let digits = body.bytes().take_while(u8::is_ascii_digit).count();
            let indent = &raw[..raw.len() - body.len()];
            if (1..=3).contains(&hashes)
                && body[hashes..].starts_with(' ')
                && !body[hashes..].trim().is_empty()
            {
                style = t.strong;
                content = &body[hashes + 1..];
                prefix = indent.into();
            } else if digits > 0
                && body[digits..].starts_with(". ")
                && !body[digits + 2..].trim().is_empty()
            {
                prefix = format!("{indent}{}", &body[..digits + 2]);
                content = &body[digits + 2..];
            } else if (body.starts_with("- ") || body.starts_with("* ") || body.starts_with("> "))
                && !body[2..].trim().is_empty()
            {
                quote = body.starts_with('>');
                if quote {
                    style = t.muted;
                }
                prefix = format!("{indent}{}", if quote { QUOTE } else { BULLET });
                content = &body[2..];
            }
            literal = body.starts_with('|') || body.contains("](");
        }
        let mut row = Line::default();
        let mut used = 0;
        let mut continuation = String::new();
        if !prefix.is_empty() {
            if disp_width(&prefix) + 2 <= w {
                continuation = if quote {
                    prefix.clone()
                } else {
                    " ".repeat(disp_width(&prefix))
                };
            } else {
                content = raw;
                prefix.clear();
                literal = true;
            }
        }
        let mut push = |s: &str, st: Style| {
            for g in s.graphemes(true) {
                let n = disp_width(g).max(1);
                if used > 0 && used + n > w {
                    out.push(std::mem::take(&mut row));
                    used = disp_width(&continuation);
                    if used > 0 {
                        row.spans.push(Span::styled(continuation.clone(), t.subtle));
                    }
                }
                if let Some(last) = row.spans.last_mut().filter(|p| p.style == st) {
                    last.content.to_mut().push_str(g);
                } else {
                    row.spans.push(Span::styled(g.to_owned(), st));
                }
                used += n;
            }
        };
        push(&prefix, t.subtle);
        if literal {
            push(content, style)
        } else {
            inline(content, style, t, &mut push)
        }
        out.push(row);
    }
}

// CJK text commonly touches emphasis without a space. Preserve stars in
// identifiers and glob patterns, and keep backtick contents literal.
fn inline(mut s: &str, normal: Style, t: &Theme, emit: &mut impl FnMut(&str, Style)) {
    while let Some(i) = s.find(['*', '`']) {
        let tail = &s[i..];
        let mark = tail.as_bytes()[0];
        let n = tail.bytes().take_while(|b| *b == mark).count();
        let before = &s[..i];
        let rest = &tail[n..];
        if before.ends_with('\\')
            || (mark == b'*'
                && (n != 2
                    || before.ends_with(|ch: char| !ch.is_whitespace() && ch.width() != Some(2))
                    || rest.starts_with(char::is_whitespace)))
        {
            emit(&s[..i + n], normal);
            s = rest;
            continue;
        }
        if mark == b'`' {
            let mut j = 0;
            while let Some(at) = rest[j..].find('`') {
                j += at;
                let len = rest[j..].bytes().take_while(|b| *b == mark).count();
                if len == n {
                    break;
                }
                j += len;
            }
            if !rest[j..].starts_with('`') {
                break;
            }
            emit(before, normal);
            emit(&tail[..n], t.subtle);
            emit(&rest[..j], t.code);
            emit(&tail[..n], t.subtle);
            s = &rest[j + n..];
        } else {
            let Some(j) = rest.find(['*', '`']) else {
                break;
            };
            let text = &rest[..j];
            if rest[j..].starts_with("**")
                && !rest[j + 2..].starts_with(['*', '/', '\\'])
                && !rest[j + 2..]
                    .starts_with(|ch: char| ch.is_alphanumeric() && ch.width() != Some(2))
                && !text.ends_with(char::is_whitespace)
                && !text.ends_with('\\')
            {
                emit(before, normal);
                emit(text, t.strong);
                s = &rest[j + 2..];
            } else {
                emit(&s[..i + n], normal);
                s = rest;
            }
        }
    }
    emit(s, normal);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rows(s: &str, w: usize) -> Vec<Line<'static>> {
        let mut lines = vec![];
        render(s, w, &Theme::new(true, false), &mut lines);
        lines
    }
    fn plain(s: &str, w: usize) -> Vec<String> {
        rows(s, w).iter().map(ToString::to_string).collect()
    }
    #[test]
    fn technical_text_stays_literal() {
        for s in [
            "src/*.rs 和 tests/*.rs",
            "src/**/*.rs",
            "2*3*4",
            "a * b * c",
            "2 ** 10",
            "--include=*.rs",
            "*italic*",
            "**unclosed",
            "2 * 3 = 6 and **unclosed",
            "a ` b ** c",
            "[**label**](url)",
            "| **a** | b |",
            r"\**literal**",
            "- ",
            "1. ",
            "#### deep",
            "#hashtag",
            "#",
        ] {
            assert_eq!(plain(s, 100), [s]);
        }
        for ch in ["*", "`"] {
            let s = format!("a{}", ch.repeat(50000));
            assert_eq!(plain(&s, 80).concat(), s);
        }
    }
    #[test]
    fn headings_and_inline_preserve_code_and_style() {
        let t = Theme::new(true, false);
        let l = rows("### Title\n**bold** and `**code**`", 80);
        assert_eq!(l[0].to_string(), "Title");
        assert_eq!(l[0].spans[0].style, t.strong);
        assert_eq!(l[1].to_string(), "bold and `**code**`");
        assert_eq!(l[1].spans[0].style, t.strong);
        assert_eq!(l[1].spans[2].style, t.subtle);
        assert_eq!(l[1].spans[3].style, t.code);
        assert!(l
            .iter()
            .flat_map(|l| &l.spans)
            .all(|s| s.style.bg.is_none()));
        assert_eq!(rows("> source", 80)[0].spans.last().unwrap().style, t.muted);
        let line = rows("因此，**只需改一处**就行。", 80);
        assert_eq!(line[0].to_string(), "因此，只需改一处就行。");
        assert_eq!(line[0].spans[1].style, t.strong);
    }
    #[test]
    fn hanging_indent_and_quote_use_display_columns() {
        assert_eq!(plain("12. abcd", 6), ["12. ab", "    cd"]);
        assert_eq!(plain("- one\n* two", 6), ["• one", "• two"]);
        assert_eq!(plain("  > 精卫", 6), ["  │ 精", "  │ 卫"]);
        assert_eq!(plain("> ab", 3).concat(), "> ab");
    }
    #[test]
    fn only_matching_fences_end_code() {
        let src = "````md\n```rust\n# example\n~~~\n````not-close\n**b**\n````\n# title";
        assert_eq!(plain(src, 50).join("\n"), src.replace("# title", "title"));
        assert_eq!(plain("~~~\n**literal**", 40), ["~~~", "**literal**"]);
    }
    #[test]
    fn styled_rows_match_grapheme_wrapping() {
        let src = "**bold** `code` e\u{301} 👩‍💻 精卫填海";
        for w in [1, 2, 4, 7, 12, 80] {
            let actual = plain(src, w);
            assert_eq!(
                actual,
                crate::ui::wrap_cols("bold `code` e\u{301} 👩‍💻 精卫填海", w)
            );
            assert!(actual
                .iter()
                .all(|s| disp_width(s) <= w || s.graphemes(true).count() == 1));
            for l in rows("**abcdefgh**", w) {
                assert!(l
                    .spans
                    .iter()
                    .all(|s| s.style == Theme::new(false, false).strong));
            }
        }
        assert_eq!(plain("a\x1bb", 10), ["a b"]);
    }
}
