use super::{
    string,
    workspace::{text, Result, FILE_LIMIT},
    Workspace,
};
use serde_json::{json, Value};
use std::{fs, io::Write};

impl Workspace {
    pub(super) fn edit(&mut self, v: &Value) -> Result<(String, Option<Value>)> {
        let path = self.resolve(string(v, "path")?, true)?;
        let (old, new) = (string(v, "old")?, string(v, "new")?);
        let label = path.strip_prefix(&self.root).unwrap().to_string_lossy();
        let existing = path.try_exists().map_err(|e| e.to_string())?;
        let (before, updated, line) = if existing {
            if path.metadata().map_err(|e| e.to_string())?.len() > FILE_LIMIT {
                return Err(format!(
                    "Cannot edit {label}: file exceeds 8 MiB. Read-only access is available."
                )
                .into());
            }
            let src = text(&path)?;
            let before = self.check(&path, src.as_bytes())?;
            if old.is_empty() && !src.is_empty() {
                return Err("empty old would overwrite existing content".into());
            }
            let start = src.find(old).ok_or("Exact text not found. Read the relevant section again and preserve whitespace exactly.")?;
            if !old.is_empty() && src.rfind(old) != Some(start) {
                return Err(ambiguous(&src, old).into());
            }
            if old == new {
                return Ok(("No change. The replacement is identical.".into(), None));
            }
            let line = src[..start].bytes().filter(|b| *b == b'\n').count() + 1;
            (Some(before), src.replacen(old, new, 1), line)
        } else {
            if self.was_read(&path) {
                return Err("previously read file was removed on disk".into());
            }
            if !old.is_empty() {
                return Err("file missing; creation requires empty old".into());
            }
            (None, new.to_owned(), 1)
        };
        if updated.len() as u64 > FILE_LIMIT || updated.contains('\0') {
            return Err("expected UTF-8 text up to 8 MiB".into());
        }
        let parent = path.parent().ok_or("invalid path")?;
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        tmp.write_all(updated.as_bytes())
            .and_then(|_| tmp.as_file().sync_all())
            .map_err(|e| e.to_string())?;
        if existing {
            let perms = fs::metadata(&path)
                .map_err(|e| e.to_string())?
                .permissions();
            tmp.as_file()
                .set_permissions(perms)
                .map_err(|e| e.to_string())?;
            self.check(&path, text(&path)?.as_bytes())?;
            tmp.persist(&path).map_err(|e| e.error.to_string())?;
        } else {
            tmp.persist_noclobber(&path)
                .map_err(|e| e.error.to_string())?;
        }
        let after = crate::digest(updated.as_bytes());
        let change = json!({"path":label,"kind":if existing{"modify"}else{"create"},"before":before,"after":after,"line":line});
        let message = if existing {
            format!("Updated {label} at line {line}.")
        } else {
            format!("Created {label}.")
        };
        self.note(path, Some(after));
        Ok((message, Some(change)))
    }
}

// Advance one character per hit so overlapping matches are also reported.
fn ambiguous(mut src: &str, old: &str) -> String {
    let mut lines = vec![];
    let mut number = 1;
    while let Some(i) = src.find(old) {
        number += src[..i].bytes().filter(|b| *b == b'\n').count();
        if lines.len() == 5 {
            break;
        }
        lines.push(number.to_string());
        let ch = old.chars().next().unwrap();
        number += usize::from(ch == '\n');
        src = &src[i + ch.len_utf8()..];
    }
    let count = if lines.len() == 5 && src.contains(old) {
        "more than 5".into()
    } else {
        lines.len().to_string()
    };
    format!(
        "Found {count} matches at lines {}. Include surrounding text to make old unique.",
        lines.join(", ")
    )
}
