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
        let existing = path.try_exists().map_err(|e| e.to_string())?;
        let (before, updated, line) = if existing {
            let src = text(&path)?;
            let before = self.check(&path, src.as_bytes())?;
            if old.is_empty() && !src.is_empty() {
                return Err("empty old would overwrite existing content".into());
            }
            let start = src.find(old).ok_or("old not found")?;
            if !old.is_empty() && src.rfind(old) != Some(start) {
                return Err("old is ambiguous; include more context".into());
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
        let change = json!({"path":path.strip_prefix(&self.root).unwrap().to_string_lossy(),"kind":if existing{"modify"}else{"create"},"before":before,"after":crate::digest(updated.as_bytes()),"line":line});
        self.note(path, updated.as_bytes());
        let preview = |s: &str| s.chars().take(300).collect::<String>();
        Ok((
            format!("ok: line {line}\n- {}\n+ {}", preview(old), preview(new)),
            Some(change),
        ))
    }
}
