//! Workspace-local append-only event logs. Never save a trimmed context.
use crate::{digest, Error, ModelConfig, Record, Redactor, Result};
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}
pub fn directory(home: &Path, root: &Path) -> PathBuf {
    home.join("sessions")
        .join(digest(root.as_os_str().as_encoded_bytes()))
}

pub struct Session {
    pub id: String,
    file: File,
    seq: u64,
    run_id: u64,
    failed: bool,
    secrets: Redactor,
    pub prompt_changed: bool,
}

fn header(line: &str) -> Result<Value> {
    let h: Value = serde_json::from_str(line)?;
    if h["type"] != "session" || h["version"] != 2 {
        return Err(Error::Msg("unsupported session format, expected v2".into()));
    }
    Ok(h)
}

pub fn list(dir: &Path) -> Result<Vec<String>> {
    if !dir.try_exists()? {
        return Ok(vec![]);
    }
    let mut ids = vec![];
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file() && path.extension().is_some_and(|x| x == "jsonl") {
            let id = path.file_stem().unwrap().to_string_lossy().into_owned();
            if selection(dir, &id).is_ok() {
                ids.push(id)
            }
        }
    }
    ids.sort_unstable_by(|a, b| b.cmp(a));
    Ok(ids)
}

fn path_for(dir: &Path, id: &str) -> Result<PathBuf> {
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
        return Err(Error::Msg("invalid session id".into()));
    }
    let path = dir.join(format!("{id}.jsonl"));
    if !path.symlink_metadata()?.is_file() {
        return Err(Error::Msg("invalid session path".into()));
    }
    Ok(path)
}

pub fn selection(dir: &Path, id: &str) -> Result<(String, Option<crate::Effort>)> {
    let file = File::open(path_for(dir, id)?)?;
    let h = header(
        &BufReader::new(file)
            .lines()
            .next()
            .unwrap_or(Ok(String::new()))?,
    )?;
    let provider = h["provider"]
        .as_str()
        .ok_or_else(|| Error::Msg("missing session provider".into()))?;
    let model = h["model"]
        .as_str()
        .ok_or_else(|| Error::Msg("missing session model".into()))?;
    Ok((
        format!("{provider}/{model}"),
        serde_json::from_value(h["effort"].clone())?,
    ))
}

// Compare the same allowlist we persist. A credential rotation is not a model change.
fn parameters(p: &ModelConfig, secrets: &Redactor) -> Value {
    let mut v = json!({"provider":p.provider,"model":p.model,"origin":p.origin(),
        "endpoint_id":digest(p.base_url.as_bytes()),"effort":p.effort,"wire_effort":p.wire_effort,
        "max_turns":p.max_turns,"max_tokens":p.max_tokens,"context_size":p.context_size});
    if let Some(t) = &p.thinking {
        v["thinking"] = t.clone()
    }
    if let Some(c) = &p.cache_control {
        v["cache_control"] = c.clone()
    }
    for field in ["wire_effort", "thinking", "cache_control"] {
        if let Some(value) = v.get_mut(field) {
            redact(value, secrets)
        }
    }
    v
}

impl Session {
    pub fn create(
        dir: &Path,
        root: &Path,
        secrets: Redactor,
        p: &ModelConfig,
        prompt: &str,
    ) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let id = format!("{stamp}-{:x}", std::process::id());
        let mut opts = OpenOptions::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .create_new(true)
            .read(true)
            .write(true)
            .open(dir.join(format!("{id}.jsonl")))?;
        file.try_lock()
            .map_err(|_| Error::Msg("session busy".into()))?;
        let mut s = Self {
            id,
            file,
            seq: 0,
            run_id: 0,
            failed: false,
            secrets,
            prompt_changed: false,
        };
        let mut h = parameters(p, &s.secrets);
        h["type"] = json!("session");
        h["version"] = json!(2);
        h["id"] = json!(s.id);
        h["workspace"] = json!(root);
        h["agent_version"] = json!(env!("CARGO_PKG_VERSION"));
        h["prompt_id"] = json!(prompt);
        s.line(h)?;
        Ok(s)
    }
    pub fn resume(
        dir: &Path,
        id: &str,
        root: &Path,
        secrets: Redactor,
        p: &ModelConfig,
        prompt: &str,
    ) -> Result<(Self, Vec<Record>, bool)> {
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .open(path_for(dir, id)?)?;
        file.try_lock()
            .map_err(|_| Error::Msg("session already in use".into()))?;
        let mut reader = BufReader::new(&file);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let h = header(&line)?;
        if !line.ends_with('\n')
            || h["seq"] != 1
            || h["id"] != id
            || h["workspace"] != json!(root)
            || parameters(p, &secrets)
                .as_object()
                .unwrap()
                .iter()
                .any(|(key, v)| h.get(key) != Some(v))
            || h.get("thinking").is_some() != p.thinking.is_some()
            || h.get("cache_control").is_some() != p.cache_control.is_some()
        {
            return Err(Error::Msg(
                "session workspace, model, endpoint or parameters changed; start a new session"
                    .into(),
            ));
        }
        let mut valid = line.len() as u64;
        let mut records = Vec::new();
        let (mut seq, mut run_id) = (1, 0);
        let mut incomplete = false;
        let mut bytes = vec![];
        loop {
            bytes.clear();
            if reader.read_until(b'\n', &mut bytes)? == 0 {
                break;
            }
            if !bytes.ends_with(b"\n") {
                // Only discard uncommitted bytes after the final newline.
                file.set_len(valid)?;
                incomplete = true;
                break;
            }
            valid += bytes.len() as u64;
            let row: Value = serde_json::from_slice(&bytes)?;
            if row["seq"] != seq + 1 {
                return Err(Error::Msg("session sequence mismatch".into()));
            }
            seq += 1;
            run_id = row["run_id"]
                .as_u64()
                .ok_or_else(|| Error::Msg("missing run id".into()))?;
            records.push(serde_json::from_value(row)?)
        }
        incomplete |= records
            .last()
            .is_some_and(|r| !matches!(r, Record::RunEnd { .. }));
        let prompt_changed = h["prompt_id"] != prompt;
        Ok((
            Self {
                id: id.into(),
                file,
                seq,
                run_id,
                failed: false,
                secrets,
                prompt_changed,
            },
            records,
            incomplete,
        ))
    }
    fn line(&mut self, mut value: Value) -> Result<()> {
        if self.failed {
            return Err(Error::Msg(
                "session log unavailable; restart or use --no-session".into(),
            ));
        }
        self.seq += 1;
        value["seq"] = json!(self.seq);
        value["time_ms"] = json!(now());
        if self.run_id > 0 {
            value["run_id"] = json!(self.run_id)
        }
        let mut bytes = serde_json::to_vec(&value)?;
        bytes.push(b'\n');
        if let Err(e) = self.file.write_all(&bytes).and_then(|_| self.file.flush()) {
            self.failed = true;
            return Err(Error::Msg(format!("session write failed: {e}")));
        }
        Ok(())
    }
    pub fn append(&mut self, record: &Record) -> Result<()> {
        if matches!(record, Record::RunStart { .. }) {
            self.run_id += 1
        }
        // A prompt, tool argument or tool output can quote the configured
        // credential. Redact payloads without rewriting event names or IDs.
        let mut row = serde_json::to_value(record)?;
        for field in ["input", "output", "error", "change"] {
            if let Some(v) = row.get_mut(field) {
                redact(v, &self.secrets)
            }
        }
        if let Some(blocks) = row.get_mut("content").and_then(Value::as_array_mut) {
            for block in blocks {
                for field in ["text", "thinking", "input"] {
                    if let Some(v) = block.get_mut(field) {
                        redact(v, &self.secrets)
                    }
                }
            }
        }
        self.line(row)
    }
}

fn redact(v: &mut Value, key: &Redactor) {
    match v {
        Value::String(text) => key.apply(text),
        Value::Array(a) => a.iter_mut().for_each(|x| redact(x, key)),
        Value::Object(o) => o.values_mut().for_each(|x| redact(x, key)),
        _ => (),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exclusive_log_reopens_after_interrupted_write() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        let cfg: crate::Settings =
            serde_json::from_str(include_str!("../../settings.example.json")).unwrap();
        let p = cfg.resolve(&cfg.default_model, None).unwrap();
        let keys = || cfg.redactor();
        let mut s = Session::create(root, root, keys(), &p, "v1").unwrap();
        let id = s.id.clone();
        let open = || Session::resume(root, &id, root, keys(), &p, "v1");
        assert!(open().is_err());
        s.append(&Record::RunStart {
            input: "test YOUR_API_KEY".into(),
            mode: "plain".into(),
        })
        .unwrap();
        s.file.write_all(b"{\"seq\":3,").unwrap();
        drop(s);
        let (mut s, events, incomplete) = open().unwrap();
        assert!(incomplete);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0],Record::RunStart{input,..} if input=="test [redacted]"));
        s.append(&Record::RunStart {
            input: "recover".into(),
            mode: "plain".into(),
        })
        .unwrap();
        drop(s);
        assert_eq!(open().unwrap().1.len(), 2);
        assert!(Session::resume(root, "../file", root, keys(), &p, "v1").is_err());
    }
}
