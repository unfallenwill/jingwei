mod edit;
mod search;
mod workspace;

use crate::CancelToken;
use serde_json::{json, Value};
pub(crate) use workspace::Workspace;
use workspace::{text, Result};

const LIMIT: usize = 50_000;
pub(crate) fn schemas() -> Vec<Value> {
    let string = json!({"type":"string"});
    let positive = json!({"type":"integer","minimum":1});
    let tool = |name: &str, desc: &str, props: Value, required: &[&str]| {
        json!({
            "name":name,"description":desc,"input_schema":{"type":"object","properties":props,"required":required,"additionalProperties":false}
        })
    };
    vec![
        tool("Glob","List files matching a glob relative to path (default .), e.g. **/*.rs.",json!({"pattern":string,"path":string}),&["pattern"]),
        tool("Read","Read UTF-8 text before editing. Optional 1-based line offset and line count limit.",json!({"path":string,"offset":positive,"limit":positive}),&["path"]),
        tool("Edit","Replace one unique exact old with new after Read. Use empty old only to create a file or fill a previously read empty file.",json!({"path":string,"old":string,"new":string}),&["path","old","new"]),
        tool("Grep","Search text by Rust regex under path (default .), optionally filtered by glob. Returns path:line:text.",json!({"pattern":string,"path":string,"glob":string}),&["pattern"])
    ]
}
fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key]
        .as_str()
        .ok_or_else(|| format!("{key} must be a string").into())
}

impl Workspace {
    pub(crate) fn call(
        &mut self,
        name: &str,
        input: &Value,
        cancel: &CancelToken,
    ) -> Result<(String, Option<Value>, Option<String>)> {
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        static SCHEMAS: std::sync::LazyLock<Vec<Value>> = std::sync::LazyLock::new(schemas);
        let tool = SCHEMAS
            .iter()
            .find(|t| t["name"] == name)
            .ok_or_else(|| format!("unknown tool {name}"))?;
        for (key, value) in input.as_object().ok_or("expected object")? {
            match tool["input_schema"]["properties"][key]["type"].as_str() {
                Some("string") if value.is_string() => (),
                Some("integer") if value.as_u64().is_some_and(|v| v > 0) => (),
                _ => return Err(format!("invalid argument {key}").into()),
            }
        }
        let out = match name {
            "Read" => return self.read(input).map(|(s, path)| (s, None, Some(path))),
            "Glob" | "Grep" => self.search(name, input, cancel)?,
            "Edit" => return self.edit(input).map(|(s, c)| (s, c, None)),
            _ => return Err("unknown tool".into()),
        };
        Ok((out, None, None))
    }

    fn read(&mut self, v: &Value) -> Result<(String, String)> {
        let path = self.resolve(string(v, "path")?, false)?;
        let src = text(&path)?;
        let offset = v["offset"].as_u64().unwrap_or(1) - 1;
        let count = v["limit"].as_u64().unwrap_or(u64::MAX);
        let mut out = String::new();
        for (n, line) in src.split_inclusive('\n').enumerate().skip(offset as usize) {
            if n as u64 - offset >= count || out.len() + line.len() > LIMIT {
                if out.is_empty() {
                    out.push_str(&line[..line.floor_char_boundary(LIMIT.min(line.len()))]);
                }
                out.push_str(&format!("\n[truncated at line {}]", n + 1));
                break;
            }
            out.push_str(line);
        }
        if !src.is_empty() && out.is_empty() {
            return Err("offset beyond end of file".into());
        }
        let rel = path
            .strip_prefix(&self.root)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        self.note(path, src.as_bytes());
        Ok((out, rel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    fn call(ws: &mut Workspace, name: &str, input: Value) -> Result<String> {
        ws.call(name, &input, &CancelToken::new()).map(|v| v.0)
    }
    #[test]
    fn four_names_and_no_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(dir.path()).unwrap();
        assert_eq!(
            schemas()
                .iter()
                .map(|s| s["name"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["Glob", "Read", "Edit", "Grep"]
        );
        for name in [
            "bash",
            "write_file",
            "edit_file",
            "read_file",
            "spawn_agent",
            "mcp__test",
            "grep",
        ] {
            assert!(call(&mut ws, name, json!({}))
                .unwrap_err()
                .text
                .contains("unknown tool"))
        }
    }
    #[test]
    fn exact_edits_require_observed_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("src/a");
        let mut ws = Workspace::new(dir.path()).unwrap();
        let create = json!({"path":"src/a","old":"","new":"aaa\n三\n"});
        call(&mut ws, "Edit", create.clone()).unwrap();
        assert!(call(&mut ws, "Edit", create).is_err());
        let mut ws = Workspace::new(dir.path()).unwrap();
        let edit = json!({"path":"src/a","old":"三","new":"四"});
        assert!(call(&mut ws, "Edit", edit.clone()).is_err());
        assert_eq!(
            call(
                &mut ws,
                "Read",
                json!({"path":"src/a","offset":2,"limit":1})
            )
            .unwrap(),
            "三\n"
        );
        assert!(call(
            &mut ws,
            "Edit",
            json!({"path":"src/a","old":"aa","new":"b"})
        )
        .is_err());
        fs::write(&path, "三 outside").unwrap();
        assert!(call(&mut ws, "Edit", edit.clone())
            .unwrap_err()
            .text
            .contains("changed"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "三 outside");
        call(&mut ws, "Read", json!({"path":"src/a"})).unwrap();
        call(&mut ws, "Edit", edit).unwrap();
        assert_eq!(fs::read_to_string(path).unwrap(), "四 outside");
    }
    #[test]
    fn searches_are_ordered_bounded_and_cancellable() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.rs", "b.rs", "x.txt", "src/c.rs", "target/d.rs"] {
            let p = dir.path().join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "first\nfn main(){}").unwrap()
        }
        let mut ws = Workspace::new(dir.path()).unwrap();
        assert_eq!(
            call(&mut ws, "Glob", json!({"pattern":"**/*.rs"})).unwrap(),
            "a.rs\nb.rs\nsrc/c.rs\n"
        );
        assert_eq!(
            call(
                &mut ws,
                "Grep",
                json!({"pattern":"^fn","glob":"*.rs","path":"src"})
            )
            .unwrap(),
            "src/c.rs:2:fn main(){}\n"
        );
        assert_eq!(
            call(&mut ws, "Grep", json!({"pattern":"absent"})).unwrap(),
            "no matches"
        );
        assert!(call(&mut ws, "Grep", json!({"pattern":"("})).is_err());
        fs::write(dir.path().join("big"), "xxx\n".repeat(501)).unwrap();
        assert!(call(&mut ws, "Grep", json!({"pattern":"x","path":"big"}))
            .unwrap()
            .contains("truncated"));
        let token = CancelToken::new();
        token.cancel();
        assert!(ws.call("Glob", &json!({"pattern":"**"}), &token).is_err());
    }
    #[test]
    fn outside_paths_are_denied() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(root.path()).unwrap();
        let mut paths = vec![outside.path().join("file"), "../file".into()];
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.path(), root.path().join("out")).unwrap();
            paths.push("out/file".into());
        }
        fs::write(outside.path().join("file"), "outside").unwrap();
        for p in paths {
            assert!(call(&mut ws, "Read", json!({"path":p})).is_err());
            assert!(call(&mut ws, "Glob", json!({"path":p,"pattern":"*"})).is_err());
            assert!(call(
                &mut ws,
                "Edit",
                json!({"path":p.with_extension("new"),"old":"","new":"x"})
            )
            .is_err());
        }
        assert!(!outside.path().join("file.new").exists())
    }
}
