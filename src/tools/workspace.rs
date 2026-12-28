use crate::digest;
use std::{
    collections::HashMap,
    fs,
    io::{self, Read},
    path::{Component, Path, PathBuf},
};

#[derive(Debug)]
pub(crate) struct Failure {
    pub text: String,
    pub kind: Option<&'static str>,
}
impl Failure {
    fn denied(reason: &str) -> Self {
        Self {
            text: reason.into(),
            kind: Some("boundary"),
        }
    }
}
impl From<String> for Failure {
    fn from(text: String) -> Self {
        Self { text, kind: None }
    }
}
impl From<&str> for Failure {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}
impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.text.fmt(f)
    }
}
pub(super) type Result<T> = std::result::Result<T, Failure>;
pub(crate) struct Workspace {
    pub(super) root: PathBuf,
    // A read-only observation guards against recreating a deleted file but cannot authorize an edit.
    seen: HashMap<PathBuf, Option<String>>,
}

impl Workspace {
    pub fn new(root: &Path) -> io::Result<Self> {
        Ok(Self {
            root: root.canonicalize()?,
            seen: HashMap::new(),
        })
    }

    // Keep model-facing paths consistent across Glob, Grep, Read and Edit.
    pub(super) fn label(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap()
            .to_string_lossy()
            .replace(std::path::MAIN_SEPARATOR, "/")
    }

    // Validate every existing component, including the parent of a new file.
    // A broken symlink is never a missing directory.
    pub(super) fn resolve(&self, name: &str, create: bool) -> Result<PathBuf> {
        let path = Path::new(name);
        if name.is_empty() {
            return Err("empty path".into());
        }
        let mut current = self.root.clone();
        for part in path.strip_prefix(&self.root).unwrap_or(path).components() {
            match part {
                Component::CurDir => continue,
                Component::Normal(name) => current.push(name),
                _ => return Err(Failure::denied("path outside workspace")),
            }
            match current.symlink_metadata() {
                Ok(m) if m.is_symlink() => {
                    current = current.canonicalize().map_err(|e| e.to_string())?;
                    if !current.starts_with(&self.root) {
                        return Err(Failure::denied("symlink outside workspace"));
                    }
                }
                Ok(_) => (),
                Err(e) if create && e.kind() == io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.to_string().into()),
            }
        }
        if current
            .components()
            .any(|part| part.as_os_str() == ".jingwei")
        {
            return Err(Failure::denied("private jingwei data"));
        }
        Ok(current)
    }

    pub fn clear_reads(&mut self) {
        self.seen.clear()
    }
    pub(super) fn note(&mut self, path: PathBuf, hash: Option<String>) {
        self.seen.insert(path, hash);
    }
    pub(super) fn was_read(&self, path: &Path) -> bool {
        self.seen.contains_key(path)
    }

    pub(super) fn check(&self, path: &Path, bytes: &[u8]) -> Result<String> {
        let seen = self
            .seen
            .get(path)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("Read {} before editing.", self.label(path)))?;
        if *seen != digest(bytes) {
            return Err("File changed since the last Read. Read it again before editing.".into());
        }
        Ok(seen.clone())
    }
    pub fn instructions(&self) -> Result<String> {
        match self.root.join("AGENTS.md").symlink_metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
            _ => text(&self.resolve("AGENTS.md", false)?),
        }
    }
}

pub(super) const FILE_LIMIT: u64 = 8 * 1024 * 1024;
pub(super) fn text(path: &Path) -> Result<String> {
    let meta = path.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("expected a regular file".into());
    }
    if meta.len() > FILE_LIMIT {
        return Err("file exceeds 8 MiB".into());
    }
    let mut buf = String::new();
    fs::File::open(path)
        .and_then(|f| f.take(FILE_LIMIT + 1).read_to_string(&mut buf))
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > FILE_LIMIT || buf.contains('\0') {
        return Err("expected UTF-8 text up to 8 MiB".into());
    }
    Ok(buf)
}
