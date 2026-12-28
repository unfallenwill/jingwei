use super::{
    string,
    text::{open, Finish, Scan},
    workspace::{Result, FILE_LIMIT},
    Workspace,
};
use crate::CancelToken;
use serde_json::Value;
use std::collections::VecDeque;

pub(super) const READ_LINES: u64 = 200;
pub(super) const MAX_READ_LINES: u64 = 2000;
pub(super) const READ_BYTES: usize = 16 * 1024;

impl Workspace {
    pub(super) fn read(&mut self, v: &Value, cancel: &CancelToken) -> Result<(String, String)> {
        let around = v["around"].as_u64();
        let offset = v["offset"].as_u64();
        if around.is_some() && offset.is_some() {
            return Err("Use around or offset, not both.".into());
        }
        if v.get("byte_offset").is_some() && offset.is_none() {
            return Err(
                "byte_offset requires offset. Copy both from the continuation hint.".into(),
            );
        }
        let target = around.or(offset).unwrap_or(1);
        let limit = v["limit"].as_u64().unwrap_or(READ_LINES);
        let skip = v["byte_offset"].as_u64().unwrap_or(0);
        let first = if around.is_some() {
            target.saturating_sub(limit / 2).max(1)
        } else {
            target
        };
        let path = self.resolve(string(v, "path")?, false)?;
        let (file, len) = open(&path)?;
        let editable = len <= FILE_LIMIT;
        let mut page = Page::default();
        let mut more = false;
        let scan = Scan {
            first,
            skip,
            cap: READ_BYTES,
            finish: if editable {
                Finish::Digest
            } else {
                Finish::Stop
            },
        };
        let (last, hash) = scan.run(file, cancel, |n, line, long| {
            if n - first >= limit {
                more = v.get("limit").is_none();
                return false;
            }
            if n < target {
                if long {
                    page = Page::default();
                } else {
                    while page.bytes + line.len() > READ_BYTES {
                        page.pop_first();
                    }
                    page.push(line);
                }
                return true;
            }
            // Prefer the lines closest to the target. Never evict the target.
            if long && n != target {
                more = true;
                return false;
            }
            // The candidate is "after" lines below the target. The oldest
            // buffered line is farther away iff the buffer spans > 2*after.
            let after = n - target;
            while page.bytes + line.len() > READ_BYTES && page.lines.len() as u64 > after * 2 {
                page.pop_first();
            }
            if page.bytes + line.len() > READ_BYTES {
                more = true;
                return false;
            }
            page.push(line);
            page.end = n;
            page.partial = long;
            !long && !(v.get("limit").is_some() && n - first + 1 == limit)
        })?;
        if page.end == 0 && (last > 0 || target != 1 || skip != 0) {
            return Err(if last == 0 {
                "File is empty. Read without a range.".into()
            } else {
                format!("Requested line {target} exceeds the file length of {last} lines. Use offset=1 through offset={last}.").into()
            });
        }
        let mut out = String::new();
        if !editable {
            out.push_str("[Read-only: file exceeds the 8 MiB editing limit.]\n");
        }
        if page.end == 0 {
            out.push_str("[Empty file.]")
        } else {
            if let Some(n) = around {
                let start = page.end + 1 - page.lines.len() as u64;
                out.push_str(&format!("[Lines {start}-{}. Target: {n}.]\n\n", page.end));
            }
            for line in &page.lines {
                out.push_str(line)
            }
            if page.partial {
                let next = skip + page.lines.back().unwrap().len() as u64;
                out.push_str(&format!(
                    "\n[Line {} continues. Read with offset={}, byte_offset={next}.]",
                    page.end, page.end
                ));
            } else if more {
                out.push_str(&format!(
                    "\n[More below. Continue with offset={}.]",
                    page.end + 1
                ));
            }
        }
        let rel = path
            .strip_prefix(&self.root)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        self.note(path, hash);
        Ok((out, rel))
    }
}

#[derive(Default)]
struct Page {
    lines: VecDeque<String>,
    bytes: usize,
    end: u64,
    partial: bool,
}
impl Page {
    fn pop_first(&mut self) {
        self.bytes -= self.lines.pop_front().unwrap().len();
    }
    fn push(&mut self, line: &str) {
        self.lines.push_back(line.to_owned());
        self.bytes += line.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    fn read(ws: &mut Workspace, mut args: Value) -> Result<String> {
        args["path"] = json!("file");
        ws.call("Read", &args, &CancelToken::new()).map(|r| r.0)
    }
    #[test]
    fn long_line_continuations_reconstruct_exact_utf8_and_line_endings() {
        let d = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(d.path()).unwrap();
        let src = format!("{}\r\nsecond\nlast", "精卫🌍".repeat(20000));
        fs::write(d.path().join("file"), &src).unwrap();
        let mut joined = String::new();
        loop {
            let page = read(&mut ws, json!({"offset":1,"byte_offset":joined.len()})).unwrap();
            let Some((part, hint)) = page.split_once("\n[Line 1 continues.") else {
                joined.push_str(&page);
                break;
            };
            assert!(!part.is_empty() && part.len() <= READ_BYTES);
            joined.push_str(part);
            assert_eq!(
                hint,
                format!(" Read with offset=1, byte_offset={}.]", joined.len())
            );
        }
        assert_eq!(joined, src);
        assert!(read(&mut ws, json!({"offset":1,"byte_offset":2})).is_err());
        assert!(read(&mut ws, json!({"offset":2,"byte_offset":8})).is_err());
        assert!(read(&mut ws, json!({"offset":3,"byte_offset":4})).is_err());
    }

    #[test]
    fn around_keeps_target_and_explicit_ranges_have_no_false_more_hint() {
        let d = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(d.path()).unwrap();
        let path = d.path().join("file");
        fs::write(
            &path,
            format!(
                "{}\n{}\ntarget\n{}\ntail",
                "x".repeat(READ_BYTES * 2),
                "y".repeat(12000),
                "z".repeat(12000)
            ),
        )
        .unwrap();
        let page = read(&mut ws, json!({"around":3})).unwrap();
        assert!(page.contains("target\n") && page.contains("offset=4"));
        fs::write(&path, "a\r\nb\nc").unwrap();
        assert_eq!(
            read(&mut ws, json!({"offset":1,"limit":1})).unwrap(),
            "a\r\n"
        );
        assert_eq!(
            read(&mut ws, json!({"around":1,"limit":2})).unwrap(),
            "[Lines 1-2. Target: 1.]\n\na\r\nb\n"
        );
        assert!(read(&mut ws, json!({"around":4}))
            .unwrap_err()
            .text
            .contains("3 lines"));
        for args in [
            json!({"offset":0}),
            json!({"limit":2001}),
            json!({"limit":1.5}),
            json!({"around":2,"offset":1}),
            json!({"around":1,"byte_offset":0}),
            json!({"byte_offset":0}),
        ] {
            assert!(read(&mut ws, args).is_err());
        }
        fs::write(&path, "").unwrap();
        assert_eq!(read(&mut ws, json!({})).unwrap(), "[Empty file.]");
        ws.call(
            "Edit",
            &json!({"path":"file","old":"","new":"first"}),
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(fs::read_to_string(path).unwrap(), "first");
    }
    #[test]
    fn invalid_tail_never_authorizes_an_edit() {
        let d = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(d.path()).unwrap();
        let path = d.path().join("file");
        for bad in [0, 0xff, 0xe4] {
            let mut data = b"line\n".repeat(20000);
            data.push(bad);
            fs::write(&path, data).unwrap();
            assert!(read(&mut ws, json!({"limit":1})).is_err());
            assert!(!ws.was_read(&path));
        }
    }
}
