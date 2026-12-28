use super::{
    string,
    workspace::{text, Result, FILE_LIMIT},
    Workspace, LIMIT,
};
use crate::CancelToken;
use globset::GlobBuilder;
use serde_json::Value;
use walkdir::WalkDir;

impl Workspace {
    pub(super) fn search(&self, name: &str, v: &Value, cancel: &CancelToken) -> Result<String> {
        let base = self.resolve(v["path"].as_str().unwrap_or("."), false)?;
        let pattern = string(v, "pattern")?;
        let (glob, regex) = if name == "Glob" {
            (pattern, None)
        } else {
            (
                v["glob"].as_str().unwrap_or("**"),
                Some(regex::Regex::new(pattern).map_err(|e| e.to_string())?),
            )
        };
        let matcher = GlobBuilder::new(glob)
            .literal_separator(true)
            .build()
            .map_err(|e| e.to_string())?
            .compile_matcher();
        let mut result = String::new();
        let mut hits = 0;
        let mut skipped = 0;
        let mut truncated = false;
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
            let entry = entry.map_err(|e| e.to_string())?;
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            let rel = if path == base || (regex.is_some() && !glob.contains('/')) {
                std::path::Path::new(entry.file_name())
            } else {
                path.strip_prefix(&base).unwrap()
            };
            if !matcher.is_match(rel) {
                continue;
            }
            let label = path.strip_prefix(&self.root).unwrap().display();
            if let Some(re) = &regex {
                if entry.metadata().map_err(|e| e.to_string())?.len() > FILE_LIMIT {
                    skipped += 1;
                    continue;
                }
                let src = match text(path) {
                    Ok(t) => t,
                    Err(_) if path != base => {
                        skipped += 1;
                        continue;
                    }
                    Err(e) => return Err(e),
                };
                for (n, line) in src.lines().enumerate() {
                    if cancel.is_cancelled() {
                        return Err("cancelled".into());
                    }
                    if re.is_match(line) {
                        result.push_str(&format!("{label}:{}:{line}\n", n + 1));
                        hits += 1;
                        if hits >= 500 || result.len() >= LIMIT {
                            break;
                        }
                    }
                }
            } else {
                result.push_str(&format!("{label}\n"));
                hits += 1;
            }
            if hits >= 500 || result.len() >= LIMIT {
                truncated = true;
                break;
            }
        }
        if truncated {
            result.truncate(result.floor_char_boundary(LIMIT));
            result.push_str("\n[truncated]")
        }
        if skipped > 0 {
            result.push_str(&format!(
                "[skipped {skipped} unreadable, binary or oversized files]"
            ))
        }
        if result.is_empty() {
            result.push_str("no matches")
        }
        Ok(result)
    }
}
