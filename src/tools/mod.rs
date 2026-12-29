mod edit;
mod read;
mod search;
mod text;
mod workspace;

use crate::CancelToken;
use serde_json::{json, Value};
use workspace::Result;
pub(crate) use workspace::Workspace;

pub(crate) fn schemas() -> Vec<Value> {
    use read::{MAX_READ_LINES, READ_BYTES, READ_LINES};
    let string = json!({"type":"string"});
    let position = |desc: &str| json!({"type":"integer","minimum":1,"description":desc});
    let search_offset =
        position("First result to return (1-based). Copy from the continuation hint.");
    let tool = |name: &str, desc: &str, mut props: Value, required: &[&str]| {
        props["description"] = json!({"type":"string","description":"Briefly state the purpose of this operation in the user's language. Do not repeat arguments, expose secrets or claim success."});
        // Ask models for a caption, but legacy clients may still omit it.
        let required: Vec<_> = required.iter().copied().chain(["description"]).collect();
        json!({"name":name,"description":desc,"input_schema":{"type":"object","properties":props,"required":required,"additionalProperties":false}})
    };
    vec![
        tool("Glob","Find files by glob relative to path (default .), e.g. **/*.rs. Returns workspace-relative paths in stable order.",
             json!({"pattern":string,"path":string,"offset":search_offset}),&["pattern"]),
        tool("Read",&format!("Read UTF-8 text. Use around for a Grep hit or offset and limit for a range. Defaults to {READ_LINES} lines, capped at {} KiB.",READ_BYTES/1024),
             json!({"path":string,"around":position("Center on this 1-based line. Omit offset and byte_offset."),
                "offset":position("First line to return (1-based). Omit around."),
                "limit":{"type":"integer","minimum":1,"maximum":MAX_READ_LINES,"description":"Number of lines to read."},
                "byte_offset":{"type":"integer","minimum":0,"description":"Only with offset. Copy this zero-based byte position from a long-line continuation hint."}}),&["path"]),
        tool("Edit","Replace one unique exact occurrence of old with new. Read existing files first and preserve whitespace. Use empty old to create a file or fill a previously read empty file. Use empty new to delete matched text.",
             json!({"path":string,"old":string,"new":string}),&["path","old","new"]),
        tool("Grep","Search text by Rust regex under path, optionally filtered by glob. Returns path:line:text. Use Read with around set to a matching line.",
             json!({"pattern":string,"path":string,"glob":string,"offset":search_offset}),&["pattern"])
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
            let prop = &tool["input_schema"]["properties"][key];
            match prop["type"].as_str() {
                Some("string") if value.is_string() => (),
                Some("integer") => {
                    let min = prop["minimum"].as_u64().unwrap();
                    let max = prop["maximum"].as_u64();
                    if !value
                        .as_u64()
                        .is_some_and(|v| v >= min && max.is_none_or(|m| v <= m))
                    {
                        let range = max
                            .map_or_else(|| format!(">= {min}"), |m| format!("from {min} to {m}"));
                        return Err(format!("{key} must be an integer {range}").into());
                    }
                }
                _ => return Err(format!("invalid argument {key}").into()),
            }
        }
        let out = match name {
            "Read" => {
                return self
                    .read(input, cancel)
                    .map(|(s, path)| (s, None, Some(path)))
            }
            "Glob" | "Grep" => self.search(name, input, cancel)?,
            "Edit" => return self.edit(input).map(|(s, c)| (s, c, None)),
            _ => return Err("unknown tool".into()),
        };
        Ok((out, None, None))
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
    fn descriptions_are_requested_but_do_not_change_execution() {
        for tool in schemas() {
            let schema = &tool["input_schema"];
            assert_eq!(schema["properties"]["description"]["type"], "string");
            assert!(schema["required"]
                .as_array()
                .unwrap()
                .iter()
                .any(|k| k == "description"));
        }
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a"), "body").unwrap();
        let mut ws = Workspace::new(dir.path()).unwrap();
        assert_eq!(
            call(&mut ws, "Read", json!({"path":"a"})).unwrap(),
            call(
                &mut ws,
                "Read",
                json!({"path":"a","description":"检查配置"})
            )
            .unwrap()
        );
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
            "No matches."
        );
        assert!(call(&mut ws, "Grep", json!({"pattern":"("})).is_err());
        fs::write(dir.path().join("big"), "xxx\n".repeat(501)).unwrap();
        assert!(call(&mut ws, "Grep", json!({"pattern":"x","path":"big"}))
            .unwrap()
            .contains("offset=101"));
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
    #[test]
    fn grep_to_read_to_edit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rs");
        let src = (1..=600)
            .map(|i| format!("fn f{i}() {{}}\n"))
            .collect::<String>();
        fs::write(&path, &src).unwrap();
        let mut ws = Workspace::new(dir.path()).unwrap();
        let page = call(&mut ws, "Read", json!({"path":"a.rs"})).unwrap();
        assert!(page.contains("offset=201") && !page.contains("fn f201()"));
        let hit = call(&mut ws, "Grep", json!({"pattern":"fn f287"})).unwrap();
        let mut parts = hit.trim_end().splitn(3, ':');
        let file = parts.next().unwrap();
        let line = parts.next().unwrap().parse::<u64>().unwrap();
        let old = parts.next().unwrap();
        let page = call(&mut ws, "Read", json!({"path":file,"around":line})).unwrap();
        assert!(page.starts_with("[Lines 187-386. Target: 287.]") && page.contains(old));
        assert!(page.contains("offset=387"));
        let edit = json!({"path":file,"old":old,"new":"fn replaced() {}"});
        fs::write(&path, format!("{src}// external\n")).unwrap();
        assert!(call(&mut ws, "Edit", edit.clone())
            .unwrap_err()
            .text
            .contains("changed"));
        call(&mut ws, "Read", json!({"path":file,"around":line})).unwrap();
        assert_eq!(
            call(&mut ws, "Edit", edit).unwrap(),
            "Updated a.rs at line 287."
        );
        assert_eq!(
            call(&mut ws, "Read", json!({"path":file,"offset":287,"limit":1})).unwrap(),
            "fn replaced() {}\n"
        );
    }
    #[test]
    fn huge_files_can_be_inspected_but_not_edited() {
        let d = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(d.path()).unwrap();
        let p = d.path().join("data");
        let mut f = fs::File::create(&p).unwrap();
        use std::io::Write;
        f.write_all(&b"test\n".repeat(14000)).unwrap();
        f.set_len(100 * 1024 * 1024).unwrap();
        let page = call(&mut ws, "Read", json!({"path":"data","limit":2})).unwrap();
        assert!(page.contains("Read-only") && page.contains("test\ntest\n"));
        assert!(ws.was_read(&p));
        assert!(call(
            &mut ws,
            "Edit",
            json!({"path":"data","old":"test","new":"x"})
        )
        .unwrap_err()
        .text
        .contains("8 MiB"));
        assert!(
            call(&mut ws, "Grep", json!({"path":"data","pattern":"test"}))
                .unwrap()
                .contains("offset=101")
        );
        assert!(call(&mut ws, "Grep", json!({"pattern":"test"}))
            .unwrap()
            .contains("oversized"));
        drop(f);
        fs::remove_file(&p).unwrap();
        assert!(call(
            &mut ws,
            "Edit",
            json!({"path":"data","old":"","new":"replacement"})
        )
        .is_err());
        assert!(!p.exists());
    }

    #[test]
    fn edit_reports_ambiguous_lines_and_never_rewrites_identical_text() {
        let dir = tempfile::tempdir().unwrap();
        let mut ws = Workspace::new(dir.path()).unwrap();
        let path = dir.path().join("x");
        let create = json!({"path":"x","old":"","new":"a\naaa\naa\nunique"});
        assert_eq!(call(&mut ws, "Edit", create).unwrap(), "Created x.");
        let err = call(&mut ws, "Edit", json!({"path":"x","old":"aa","new":"b"})).unwrap_err();
        assert!(err.text.contains("3 matches at lines 2, 2, 3"));
        let file = fs::File::open(&path).unwrap();
        let (msg, change, _) = ws
            .call(
                "Edit",
                &json!({"path":"x","old":"unique","new":"unique"}),
                &CancelToken::new(),
            )
            .unwrap();
        assert!(msg.contains("identical") && change.is_none());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(
                file.metadata().unwrap().ino(),
                path.metadata().unwrap().ino()
            );
        }
        drop(file);
        assert!(call(
            &mut ws,
            "Edit",
            json!({"path":"x","old":"absent","new":"b"})
        )
        .unwrap_err()
        .text
        .contains("whitespace"));
    }
}
