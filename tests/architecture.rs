//! Cargo isolates the library from both frontends. Inside each crate check
//! production paths, including grouped imports and inline references.
use syn::{
    visit::{self, Visit},
    UseTree,
};

#[derive(Default)]
struct Edges(Vec<String>);
impl Edges {
    fn imports(&mut self, mut prefix: Vec<String>, tree: &UseTree) {
        match tree {
            UseTree::Group(g) => {
                for t in &g.items {
                    self.imports(prefix.clone(), t)
                }
            }
            UseTree::Path(p) => {
                prefix.push(p.ident.to_string());
                self.imports(prefix, &p.tree)
            }
            UseTree::Name(n) => {
                prefix.push(n.ident.to_string());
                self.0.push(prefix.join("::"))
            }
            UseTree::Rename(n) => {
                prefix.push(n.ident.to_string());
                self.0.push(prefix.join("::"))
            }
            UseTree::Glob(_) => self.0.push(prefix.join("::")),
        }
    }
}
impl<'a> Visit<'a> for Edges {
    fn visit_item(&mut self, i: &'a syn::Item) {
        if let syn::Item::Mod(m) = i {
            if m.attrs.iter().any(|a| {
                a.path().is_ident("cfg") && a.parse_args::<syn::Ident>().is_ok_and(|x| x == "test")
            }) {
                return;
            }
        }
        visit::visit_item(self, i)
    }
    fn visit_item_use(&mut self, i: &'a syn::ItemUse) {
        self.imports(vec![], &i.tree)
    }
    fn visit_path(&mut self, p: &'a syn::Path) {
        if p.segments.len() > 1 {
            self.0.push(
                p.segments
                    .iter()
                    .map(|s| s.ident.to_string())
                    .collect::<Vec<_>>()
                    .join("::"),
            );
        }
        visit::visit_path(self, p)
    }
}
fn allowed(from: &str, path: &str) -> bool {
    let mut parts = path.split("::").peekable();
    while matches!(
        parts.peek(),
        Some(&"crate" | &"super" | &"self" | &"jingwei")
    ) {
        parts.next();
    }
    let to = parts.next().unwrap_or("");
    if to == "test_util" || to == "tests" {
        return false;
    }
    if to == from {
        return true;
    }
    match to {
        "ui" | "format" | "ratatui" | "crossterm" => matches!(from, "main" | "ui"),
        "app" => matches!(from, "main" | "ui"),
        "tools" | "anthropic" => matches!(from, "lib" | "agent") && parts.count() <= 1,
        "agent" => from == "lib",
        "session" | "Session" => matches!(from, "lib" | "main" | "app" | "session"),
        "Agent" => matches!(from, "lib" | "app" | "agent"),
        "trace" | "Entry" | "Progress" | "Record" | "Usage" => matches!(
            from,
            "trace" | "session" | "agent" | "lib" | "app" | "ui" | "anthropic"
        ),
        "Redactor" => matches!(from, "app" | "session" | "lib" | "trace" | "settings"),
        "settings" | "Settings" | "ModelConfig" | "Effort" => matches!(
            from,
            "lib" | "app" | "agent" | "anthropic" | "session" | "main" | "settings"
        ),
        "std" if from == "trace" && path.starts_with("std::fs") => false,
        "ureq" => from == "anthropic",
        "Msg" => from == "ui",
        "tokio" if path.starts_with("tokio::process") => false,
        "std" if path.starts_with("std::process::Command") => false,
        _ => true,
    }
}
fn edges(source: &str) -> Vec<String> {
    let mut v = Edges::default();
    v.visit_file(&syn::parse_file(source).unwrap());
    v.0
}
#[test]
fn production_dependencies() {
    let mut failures = vec![];
    for entry in walkdir::WalkDir::new("src") {
        let file = entry.unwrap();
        let path = file.path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let relative = path
            .strip_prefix("src")
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let from = relative.split('/').next().unwrap().trim_end_matches(".rs");
        assert!(
            matches!(
                from,
                "agent"
                    | "anthropic"
                    | "app"
                    | "tools"
                    | "session"
                    | "trace"
                    | "settings"
                    | "cancel"
                    | "lib"
                    | "main"
                    | "ui"
                    | "format"
            ),
            "unclassified {relative}"
        );
        for edge in edges(&std::fs::read_to_string(path).unwrap()) {
            if !allowed(from, &edge) {
                failures.push(format!("{relative} -> {edge}"))
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}")
}
#[test]
fn catches_reverse_edges_and_internal_access() {
    let v=edges("use crate::{ui::Msg as M,tools::edit::change}; fn f(){crate::test_util::helper()} #[cfg(test)] mod tests{use crate::ui::Show;}");
    assert!(v.contains(&"crate::ui::Msg".into()));
    assert!(!v.contains(&"crate::ui::Show".into()));
    assert_eq!(v.iter().filter(|e| !allowed("agent", e)).count(), 3);
    assert!(!allowed("tools", "crate::anthropic::request"));
    for edge in [
        "crate::ui",
        "crate::agent",
        "crate::app",
        "crate::session",
        "std::fs",
        "ratatui",
    ] {
        assert!(!allowed("trace", edge), "{edge}");
    }
    assert!(!allowed("ui", "crate::session::Session"));
    assert!(!allowed("agent", "crate::ui::Msg"));
}
