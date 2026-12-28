use super::{
    string,
    text::{open, Finish, Scan},
    workspace::{Result, FILE_LIMIT},
    Workspace,
};
use crate::CancelToken;
use globset::GlobBuilder;
use serde_json::Value;
use walkdir::WalkDir;

const SEARCH_HITS: u64 = 100;
const SEARCH_BYTES: usize = 16 * 1024;
const MATCH_BYTES: usize = 512;
const LINE_BYTES: usize = 1024 * 1024;

struct Results {
    offset: u64,
    seen: u64,
    out: String,
    more: bool,
}

impl Results {
    // Use one extra hit to distinguish a full page from a truncated page.
    fn add(&mut self, row: &str) -> bool {
        self.seen += 1;
        if self.seen < self.offset {
            return true;
        }
        if self.seen - self.offset >= SEARCH_HITS || self.out.len() + row.len() + 1 > SEARCH_BYTES {
            self.more = true;
            return false;
        }
        self.out.push_str(row);
        self.out.push('\n');
        true
    }
}

fn excerpt(line: &str, m: regex::Match<'_>) -> String {
    if line.len() <= MATCH_BYTES {
        return line.to_owned();
    }
    // Reserve both ellipses. Rounding the left edge forward keeps a
    // match at the very end intact even after a multi-byte prefix.
    let budget = MATCH_BYTES - 2 * "…".len();
    let left = budget.saturating_sub(m.len()) / 2;
    let start = line.ceil_char_boundary(m.start().saturating_sub(left).min(line.len() - budget));
    let end = line.floor_char_boundary(start + budget);
    format!(
        "{}{}{}",
        if start == 0 { "" } else { "…" },
        &line[start..end],
        if end == line.len() { "" } else { "…" }
    )
}

impl Workspace {
    pub(super) fn search(&self, name: &str, v: &Value, cancel: &CancelToken) -> Result<String> {
        let base = self.resolve(v["path"].as_str().unwrap_or("."), false)?;
        let pattern = string(v, "pattern")?;
        let (glob, regex) = if name == "Glob" {
            (pattern, None)
        } else {
            (
                v["glob"].as_str().unwrap_or("**"),
                Some(regex::Regex::new(pattern).map_err(|e| {
                    let mut message = format!("Invalid regex: {e}");
                    if message.ends_with("unclosed group") {
                        message.push_str(
                            r" Close the group or escape literal parentheses with \( and \).",
                        );
                    }
                    message
                })?),
            )
        };
        let matcher = GlobBuilder::new(glob)
            .literal_separator(true)
            .build()
            .map_err(|e| format!("Invalid glob: {e}"))?
            .compile_matcher();
        let mut results = Results {
            offset: v["offset"].as_u64().unwrap_or(1),
            seen: 0,
            out: String::new(),
            more: false,
        };
        let (mut binary, mut unreadable, mut oversized, mut long_lines) = (0, 0, 0, 0);
        let entries = WalkDir::new(&base)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|e| {
                e.depth() == 0
                    || !e.file_type().is_dir()
                    || !matches!(
                        e.file_name().to_str(),
                        Some(
                            ".git"
                                | ".hg"
                                | ".svn"
                                | "target"
                                | "dist"
                                | "build"
                                | "node_modules"
                                | ".venv"
                                | "__pycache__"
                                | ".jingwei"
                        )
                    )
            });
        for entry in entries {
            if cancel.is_cancelled() {
                return Err("cancelled".into());
            }
            let entry = match entry {
                Ok(e) => e,
                Err(e) if e.depth() == 0 => return Err(e.to_string().into()),
                Err(_) => {
                    unreadable += 1;
                    continue;
                }
            };
            if !entry.file_type().is_file() {
                if entry.depth() == 0 && !entry.file_type().is_dir() {
                    return Err("expected a regular file or directory".into());
                }
                continue;
            }
            let path = entry.path();
            let direct = path == base;
            let rel = if direct || (regex.is_some() && !glob.contains('/')) {
                std::path::Path::new(entry.file_name())
            } else {
                path.strip_prefix(&base).unwrap()
            };
            if !matcher.is_match(rel) {
                continue;
            }
            let label = path.strip_prefix(&self.root).unwrap().display().to_string();
            let Some(re) = &regex else {
                if !results.add(&label) {
                    break;
                }
                continue;
            };
            let (file, size) = match open(path) {
                Ok(info) => info,
                Err(e) if direct => return Err(e),
                Err(_) => {
                    unreadable += 1;
                    continue;
                }
            };
            if !direct && size > FILE_LIMIT {
                oversized += 1;
                continue;
            }
            let checkpoint = (results.out.len(), results.seen, long_lines);
            let scan = Scan {
                first: 1,
                skip: 0,
                cap: LINE_BYTES + 2,
                finish: if size > FILE_LIMIT {
                    Finish::Stop
                } else {
                    Finish::Validate
                },
            };
            let scanned = scan.run(file, cancel, |n, line, long| {
                let line = line
                    .strip_suffix('\n')
                    .map_or(line, |s| s.strip_suffix('\r').unwrap_or(s));
                if long || line.len() > LINE_BYTES {
                    long_lines += 1;
                    return true;
                }
                let Some(m) = re.find(line) else { return true };
                results.add(&format!("{label}:{n}:{}", excerpt(line, m)))
            });
            if let Err(e) = scanned {
                if direct || cancel.is_cancelled() {
                    return Err(e);
                }
                results.out.truncate(checkpoint.0);
                results.seen = checkpoint.1;
                results.more = false;
                long_lines = checkpoint.2;
                if e.kind == Some("binary") {
                    binary += 1
                } else {
                    unreadable += 1
                }
            }
            if results.more {
                break;
            }
        }
        let mut out = results.out;
        if results.more {
            if out.is_empty() {
                return Err("Result path exceeds the output budget. Narrow the search.".into());
            }
            out.push_str(&format!(
                "[More results. Continue with offset={} or narrow the pattern.]\n",
                results.seen
            ))
        } else if out.is_empty() {
            if results.seen > 0 {
                return Err(format!(
                    "Only {} results. Use offset=1 through offset={}.",
                    results.seen, results.seen
                )
                .into());
            }
            out.push_str(if regex.is_some() {
                "No matches."
            } else {
                "No matching files."
            })
        }
        let mut skipped = Vec::new();
        for (n, reason) in [
            (binary, "binary"),
            (unreadable, "unreadable"),
            (oversized, "oversized"),
            (long_lines, "lines over 1 MiB"),
        ] {
            if n > 0 {
                skipped.push(format!("{n} {reason}"))
            }
        }
        if !skipped.is_empty() {
            if !out.ends_with('\n') {
                out.push('\n')
            }
            out.push_str(&format!("[Skipped {}.]", skipped.join(", ")));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    #[test]
    fn search_pagination_has_no_duplicates_or_false_next_pages() {
        let d = tempfile::tempdir().unwrap();
        let ws = Workspace::new(d.path()).unwrap();
        let cancel = CancelToken::new();
        for n in 1..=100 {
            fs::write(d.path().join(format!("{n:03}.txt")), "hit\n").unwrap();
        }
        for tool in ["Glob", "Grep"] {
            let query = if tool == "Glob" { "*.txt" } else { "hit" };
            let page = ws.search(tool, &json!({"pattern":query}), &cancel).unwrap();
            assert_eq!(page.lines().count(), 100);
            assert!(!page.contains("More results"));
        }
        fs::write(d.path().join("101.txt"), "hit").unwrap();
        for tool in ["Glob", "Grep"] {
            let query = if tool == "Glob" { "*.txt" } else { "hit" };
            let page = ws.search(tool, &json!({"pattern":query}), &cancel).unwrap();
            assert!(page.contains("offset=101") && !page.contains("101.txt"));
            let page = ws
                .search(tool, &json!({"pattern":query,"offset":101}), &cancel)
                .unwrap();
            assert!(page.starts_with("101.txt") && page.lines().count() == 1);
        }
    }
    #[test]
    fn grep_keeps_the_match_and_handles_long_lines_and_binary_files() {
        let d = tempfile::tempdir().unwrap();
        let ws = Workspace::new(d.path()).unwrap();
        let cancel = CancelToken::new();
        fs::write(
            d.path().join("a"),
            format!(
                "{}\n{}hit\nlast hit",
                "x".repeat(LINE_BYTES + 5),
                "中".repeat(400)
            ),
        )
        .unwrap();
        fs::write(d.path().join("b"), b"hit\n\0").unwrap();
        let page = ws
            .search("Grep", &json!({"pattern":"hit"}), &cancel)
            .unwrap();
        assert!(
            page.starts_with("a:2:…") && page.contains("hit\na:3:last hit"),
            "{page}"
        );
        assert!(page.contains("binary") && page.contains("1 MiB") && !page.contains("b:1:"));
        let line = "hit".repeat(300) + "\n";
        fs::write(d.path().join("a"), line.repeat(99)).unwrap();
        let page = ws
            .search("Grep", &json!({"pattern":"hit","path":"a"}), &cancel)
            .unwrap();
        let (body, hint) = page.split_once("[More results.").unwrap();
        assert!(body.len() <= SEARCH_BYTES && body.ends_with("…\n"));
        let next = body.lines().count() + 1;
        assert!(hint.contains(&format!("offset={next} ")));
        let rest = ws
            .search(
                "Grep",
                &json!({"pattern":"hit","path":"a","offset":next}),
                &cancel,
            )
            .unwrap();
        assert!(rest.starts_with(&format!("a:{next}:")));
    }
}
