use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;

mod user_messages;

struct Fixture {
    home: TempDir,
    root: TempDir,
    requests: thread::JoinHandle<Vec<Value>>,
}
impl Fixture {
    fn new(replies: Vec<(u16, String)>, turns: u32) -> Self {
        Self::on_request(replies, turns, |_| {})
    }
    fn on_request(
        replies: Vec<(u16, String)>,
        turns: u32,
        mut received: impl FnMut(usize) + Send + 'static,
    ) -> Self {
        let home = tempfile::tempdir().unwrap();
        let root = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        fs::create_dir(home.path().join(".jingwei")).unwrap();
        let config = json!({"default_model":"main/model-a","default_effort":"high","providers":{
            "main":{"api_key":"test-secret","base_url":url,"models":{
                "model-a":{"max_tokens":1024,"context_size":10000},
                "model-b":{"max_tokens":1024,"context_size":10000,"effort":"medium","thinking_level_map":{"max":"super","minimal":null}}
            }}
        },"max_turns":turns});
        fs::write(
            home.path().join(".jingwei/settings.json"),
            config.to_string(),
        )
        .unwrap();
        let requests = thread::spawn(move || {
            let mut requests = vec![];
            for (status, body) in replies {
                let start = Instant::now();
                let mut socket = loop {
                    if let Ok((socket, _)) = listener.accept() {
                        break socket;
                    }
                    assert!(start.elapsed() < Duration::from_secs(8), "missing request");
                    thread::sleep(Duration::from_millis(5))
                };
                let mut input = BufReader::new(&socket);
                let mut len = 0;
                let mut headers = String::new();
                loop {
                    let mut line = String::new();
                    assert!(input.read_line(&mut line).unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                        len = n.trim().parse().unwrap()
                    }
                    headers.push_str(&line.to_lowercase());
                }
                assert!(headers.starts_with("post /v1/messages "));
                assert!(headers.contains("x-api-key: test-secret"));
                assert!(headers.contains("anthropic-version: 2023-06-01"));
                let mut bytes = vec![0; len];
                input.read_exact(&mut bytes).unwrap();
                requests.push(serde_json::from_slice(&bytes).unwrap());
                received(requests.len());
                let mime = if body.starts_with("data:") {
                    "text/event-stream"
                } else {
                    "application/json"
                };
                write!(socket,"HTTP/1.1 {status} response\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            }
            requests
        });
        Self {
            home,
            root,
            requests,
        }
    }
    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_jingwei"));
        c.env("HOME", self.home.path())
            .env("USERPROFILE", self.home.path())
            .env("JINGWEI_MODEL", "ignored")
            .current_dir(self.root.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        c
    }
    fn rows(&self) -> Vec<Value> {
        let file = walkdir::WalkDir::new(self.home.path())
            .into_iter()
            .flatten()
            .find(|e| e.path().extension().is_some_and(|s| s == "jsonl"))
            .unwrap();
        let text = fs::read_to_string(file.path()).unwrap();
        assert!(!text.contains("test-secret"));
        text.lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}
fn reply(content: Value) -> (u16, String) {
    (200,json!({"content":content,"usage":{"input_tokens":42,"output_tokens":4},"stop_reason":"end_turn"}).to_string())
}
fn answer() -> (u16, String) {
    reply(json!([{"type":"text","text":"done"}]))
}
fn call(id: &str, name: &str, input: Value) -> Value {
    json!({"type":"tool_use","id":id,"name":name,"input":input})
}

#[test]
fn four_tools_full_loop_and_resume() {
    let f = Fixture::new(
        vec![
            reply(
                json!([{"type":"text","text":"intermediate"},call("1","Glob",json!({"pattern":"**/*.rs"})),call("2","Grep",json!({"pattern":"old"})),call("3","Read",json!({"path":"a.rs"}))]),
            ),
            reply(json!([
                call("4", "Edit", json!({"path":"a.rs","old":"old","new":"new"})),
                call("5", "Read", json!({"path":"a.rs"}))
            ])),
            answer(),
            answer(),
        ],
        10,
    );
    fs::write(f.root.path().join("a.rs"), "old").unwrap();
    fs::write(f.root.path().join("AGENTS.md"), "root instruction").unwrap();
    fs::write(f.root.path().join(".mcp.json"), "invalid").unwrap();
    let out = f
        .cmd()
        .args(["--model", "main/model-b", "change", "code"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"done\n");
    assert_eq!(
        fs::read_to_string(f.root.path().join("a.rs")).unwrap(),
        "new"
    );
    let rows = f.rows();
    assert_eq!(rows.last().unwrap()["status"], "completed");
    let edits = rows.iter().find(|r| r["id"] == "4").unwrap();
    assert_ne!(edits["change"]["before"], edits["change"]["after"]);
    assert_eq!(
        rows.iter().filter(|r| r["type"] == "tool_result").count(),
        5
    );
    assert_eq!(rows[1]["type"], "run_start");
    assert_eq!(rows[1]["mode"], "plain");
    assert!(rows[1].get("input").is_none());
    assert_eq!(rows[2]["type"], "user_message");
    assert_eq!(rows[2]["input"], "change code");
    assert_eq!(rows[2]["run_id"], rows[1]["run_id"]);
    assert_eq!(
        f.cmd().arg("--list").output().unwrap().stdout,
        format!("{}\n", rows[0]["id"].as_str().unwrap()).as_bytes()
    );
    let out = f.cmd().args(["--continue", "follow up"]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let all = f.rows();
    assert_eq!(&all[..rows.len()], &rows);
    for (i, r) in all.iter().enumerate() {
        assert_eq!(r["seq"], i + 1)
    }
    assert_eq!(all.last().unwrap()["run_id"], 2);
    let req = f.requests.join().unwrap();
    assert_eq!(req[0]["model"], "model-b");
    assert!(req.iter().all(|r| r["output_config"]["effort"] == "medium"));
    assert!(req[0]["system"]
        .as_str()
        .unwrap()
        .contains("root instruction"));
    assert_eq!(
        req[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["Glob", "Read", "Edit", "Grep"]
    );
    assert_eq!(req[2]["messages"][4]["content"][1]["content"], "new");
    assert_eq!(req[3]["messages"][6]["content"], "follow up");
}

#[test]
fn stdin_streaming_and_ephemeral() {
    let events = [
        json!({"type":"message_start","message":{"usage":{"input_tokens":3}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"a","name":"Glob","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"partial_json":"{\"pattern\":"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"partial_json":"\"**\"}"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","usage":{"output_tokens":4},"delta":{"stop_reason":"tool_use"}}),
        json!({"type":"message_stop"}),
    ];
    let stream = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    let f = Fixture::new(vec![(200, stream), answer()], 5);
    let mut child = f
        .cmd()
        .arg("--no-session")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"multi\nline")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(
        out.stdout,
        b"done\n",
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!f.home.path().join(".jingwei/sessions").exists());
    let r = f.requests.join().unwrap();
    assert_eq!(r[0]["messages"][0]["content"], "multi\nline");
    assert_eq!(r[1]["messages"][1]["content"][0]["input"]["pattern"], "**");
}

#[test]
fn retry_and_max_turns_are_observable() {
    let f = Fixture::new(
        vec![
            (429, "{}".into()),
            reply(json!([call(
                "1",
                "bash",
                json!({"command":"touch forbidden"})
            )])),
        ],
        1,
    );
    let out = f.cmd().arg("task").output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(!f.root.path().join("forbidden").exists());
    let rows = f.rows();
    assert_eq!(rows[4]["type"], "request_error");
    assert_eq!(rows[5]["attempt"], 2);
    assert_eq!(rows[7]["status"], "error");
    assert_eq!(rows[8]["status"], "max_turns");
    let sent = f.requests.join().unwrap();
    assert_eq!(sent[0]["output_config"]["effort"], "high");
    assert_eq!(sent[0], sent[1]);
}

#[test]
fn no_fallback_to_cli_credentials_or_environment() {
    let f = Fixture::new(vec![], 5);
    for args in [
        vec!["--model", "absent", "task"],
        vec!["--api-key", "key"],
        vec!["--effort", "bad", "task"],
        vec!["--effort", "max", "task"],
        vec!["--list", "--model", "main/model-a"],
        vec!["--no-session", "--continue"],
        vec![],
    ] {
        assert_eq!(f.cmd().args(args).output().unwrap().status.code(), Some(2))
    }
    fs::write(f.home.path().join(".jingwei/settings.json"), "{}").unwrap();
    let o = f
        .cmd()
        .env("JINGWEI_API_KEY", "test-secret")
        .arg("task")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("test-secret"));
}

#[test]
fn interrupted_stream_never_runs_partial_tool_calls() {
    let s="data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"name\":\"Edit\",\"id\":\"a\",\"input\":{\"path\":\"a\",\"old\":\"\",\"new\":\"data\"}}}\n\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n";
    let f = Fixture::new(vec![(200, s.into())], 2);
    let out = f.cmd().arg("task").output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(!f.root.path().join("a").exists());
    assert_eq!(f.rows().last().unwrap()["status"], "failed");
    f.requests.join().unwrap();
}

#[test]
fn resumed_session_requires_a_fresh_read() {
    let f = Fixture::new(
        vec![
            reply(json!([call("1", "Read", json!({"path":"a"}))])),
            answer(),
            reply(json!([call(
                "2",
                "Edit",
                json!({"path":"a","old":"old","new":"new"})
            )])),
            answer(),
        ],
        3,
    );
    fs::write(f.root.path().join("a"), "old").unwrap();
    assert!(f.cmd().arg("read").output().unwrap().status.success());
    let id = f.rows()[0]["id"].as_str().unwrap().to_owned();
    assert!(!f
        .cmd()
        .args(["--model", "main/model-b", "--resume", &id, "change"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(f
        .cmd()
        .args(["--resume", &id, "change"])
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(fs::read_to_string(f.root.path().join("a")).unwrap(), "old");
    let r = f.requests.join().unwrap();
    assert_eq!(r[3]["messages"][6]["content"][0]["is_error"], true);
}

#[cfg(unix)]
#[test]
fn sigint_during_request_closes_the_run_and_returns_130() {
    let f = Fixture::new(vec![], 5);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let path = f.home.path().join(".jingwei/settings.json");
    let mut settings: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    settings["providers"]["main"]["base_url"] =
        json!(format!("http://{}", listener.local_addr().unwrap()));
    fs::write(path, settings.to_string()).unwrap();
    let child = f.cmd().arg("task").spawn().unwrap();
    listener.set_nonblocking(true).unwrap();
    let start = Instant::now();
    let mut stream = loop {
        if let Ok((s, _)) = listener.accept() {
            break s;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(5))
    };
    stream.read_exact(&mut [0; 4]).unwrap();
    // The child is alive and has entered the request. No timing sleeps.
    assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGINT) }, 0);
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(130));
    assert!(out.stdout.is_empty());
    assert_eq!(f.rows().last().unwrap()["status"], "cancelled");
}

#[test]
fn help_does_not_need_credentials() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_jingwei"))
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .arg("--help")
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("--model") && help.contains("--effort") && help.contains("--no-session"));
    assert!(!help.contains("--api-key") && !help.contains("--max-agents"));
}

#[test]
fn mapped_effort_is_fixed_across_resume_and_legacy_logs_are_ignored() {
    let f = Fixture::new(vec![answer(), answer()], 7);
    let path = f.home.path().join(".jingwei/settings.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let model = &mut cfg["providers"]["main"]["models"]["model-b"];
    model["thinking"] = json!({"type":"adaptive"});
    model["cache_control"] = json!({"type":"ephemeral"});
    cfg["providers"]["other"] = json!({"base_url":"https://example.com","api_key":"another-secret","models":{"unused":{"context_size":1,"max_tokens":1}}});
    fs::write(&path, cfg.to_string()).unwrap();
    let run = f
        .cmd()
        .args([
            "--model",
            "main/model-b",
            "--effort",
            "max",
            "another-secret",
        ])
        .output()
        .unwrap();
    assert_eq!(
        run.stdout,
        b"done\n",
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let rows = f.rows();
    let h = &rows[0];
    assert_eq!(h["version"], 3);
    assert_eq!(h["provider"], "main");
    assert_eq!(h["model"], "model-b");
    assert_eq!(h["effort"], "max");
    assert_eq!(h["wire_effort"], "super");
    assert_eq!(h["max_turns"], 7);
    assert_eq!(h["context_size"], 10000);
    assert_eq!(h["max_tokens"], 1024);
    assert_eq!(rows[2]["input"], "[redacted]");
    let id = h["id"].as_str().unwrap();
    let dir = fs::read_dir(f.home.path().join(".jingwei/sessions"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let old = dir.join("ffff.jsonl");
    let mut old_header = h.clone();
    old_header["version"] = json!(2);
    old_header["id"] = json!("ffff");
    let legacy = format!("{old_header}\n");
    fs::write(&old, &legacy).unwrap();
    assert_eq!(
        f.cmd().arg("--list").output().unwrap().stdout,
        format!("{id}\n").as_bytes()
    );
    let invalid = f.cmd().args(["--resume", "ffff", "task"]).output().unwrap();
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("expected v3"));
    assert_eq!(fs::read_to_string(&old).unwrap(), legacy);
    let conflict = f
        .cmd()
        .args(["--continue", "--effort", "low", "task"])
        .output()
        .unwrap();
    assert_eq!(conflict.status.code(), Some(2));
    cfg["providers"]["main"]["models"]["model-b"]["effort"] = json!("low");
    fs::write(&path, cfg.to_string()).unwrap();
    assert!(f
        .cmd()
        .args(["--continue", "second"])
        .output()
        .unwrap()
        .status
        .success());
    let file = dir.join(format!("{id}.jsonl"));
    let original = fs::read(&file).unwrap();
    for (key, value) in [
        (
            "/providers/main/models/model-b/thinking_level_map/max",
            json!("different"),
        ),
        ("/providers/main/models/model-b/max_tokens", json!(512)),
        ("/providers/main/models/model-b/thinking", Value::Null),
        ("/providers/main/base_url", json!("https://example.com")),
        ("/max_turns", json!(9)),
    ] {
        let mut changed = cfg.clone();
        *changed.pointer_mut(key).unwrap() = value;
        fs::write(&path, changed.to_string()).unwrap();
        let out = f.cmd().args(["--resume", id, "task"]).output().unwrap();
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("start a new session"),
            "{key}"
        );
        assert_eq!(fs::read(&file).unwrap(), original);
    }
    let requests = f.requests.join().unwrap();
    for r in requests {
        assert_eq!(r["output_config"], json!({"effort":"super"}));
        assert_eq!(r["thinking"], h["thinking"]);
        assert_eq!(r["cache_control"], h["cache_control"]);
    }
}

#[test]
fn disabled_and_unspecified_effort_omit_output_config() {
    let f = Fixture::new(vec![answer(), answer()], 4);
    let path = f.home.path().join(".jingwei/settings.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    cfg.as_object_mut().unwrap().remove("default_effort");
    fs::write(&path, cfg.to_string()).unwrap();
    for args in [vec!["task"], vec!["--effort", "off", "task"]] {
        assert!(f.cmd().args(args).output().unwrap().status.success());
    }
    for r in f.requests.join().unwrap() {
        assert!(r.get("output_config").is_none())
    }
}

#[cfg(target_os = "linux")]
#[test]
fn tui_keeps_status_at_bottom_and_submits_only_explicit_commands() {
    use std::{
        fs::File,
        os::fd::{AsRawFd, FromRawFd},
        os::unix::process::CommandExt,
    };
    let (seen, started) = std::sync::mpsc::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let f = Fixture::on_request(
        vec![
            reply(json!([{"type":"text","text":"initial answer"}])),
            answer(),
        ],
        2,
        move |request| {
            if request == 1 {
                seen.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(8)).unwrap();
            }
        },
    );
    let mut size = libc::winsize {
        ws_row: 24,
        ws_col: 80,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    let (mut master, mut slave) = (-1, -1);
    // openpty returns two owned descriptors. Only the slave belongs in the child.
    let (mut tty, slave) = unsafe {
        assert_eq!(
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null(),
                &size
            ),
            0
        );
        libc::fcntl(master, libc::F_SETFD, libc::FD_CLOEXEC);
        (File::from_raw_fd(master), File::from_raw_fd(slave))
    };
    let mut cmd = f.cmd();
    cmd.arg("--no-session")
        .env("LC_ALL", "C")
        .env("NO_COLOR", "1")
        .stdin(slave.try_clone().unwrap())
        .stdout(slave.try_clone().unwrap())
        .stderr(slave.try_clone().unwrap());
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = cmd.spawn().unwrap();
    let mut until = |keys: &[u8], needle: &str| {
        tty.write_all(keys).unwrap();
        let mut bytes = Vec::new();
        let mut buf = [0; 8192];
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(4) {
            let mut p = libc::pollfd {
                fd: tty.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            if unsafe { libc::poll(&mut p, 1, 100) } <= 0 {
                continue;
            }
            let n = tty.read(&mut buf).unwrap();
            bytes.extend_from_slice(&buf[..n]);
            let output = String::from_utf8_lossy(&bytes);
            if output.contains(needle) {
                return output.into_owned();
            }
        }
        panic!(
            "missing {needle:?} after {keys:?}: {:?}",
            String::from_utf8_lossy(&bytes)
        );
    };
    let entered = until(b"", "\x1b[22;3H");
    for mode in ["1049", "1006", "2004"] {
        assert!(entered.contains(&format!("\x1b[?{mode}h")));
    }
    until(b"/", "leave session");
    until(b"\x1b", "\x1b[22;4H");
    until(b"\x03", "\x1b[22;3H");
    until(b"/", "leave session");
    until(b"\r", "\x1b[22;3H");
    until(b"a", "\x1b[22;4H");
    until(b"\n", "\x1b[22;3H");
    until(b"b", "\x1b[22;4H");
    until(b"\x15", "\x1b[22;3H");
    size.ws_row = 30;
    assert_eq!(unsafe { libc::ioctl(master, libc::TIOCSWINSZ, &size) }, 0);
    until(b"", "\x1b[28;3H");
    size.ws_row = 3;
    assert_eq!(unsafe { libc::ioctl(master, libc::TIOCSWINSZ, &size) }, 0);
    until(b"", "\x1b[1;3H");
    size.ws_row = 30;
    assert_eq!(unsafe { libc::ioctl(master, libc::TIOCSWINSZ, &size) }, 0);
    until(b"", "jingwei");
    until(b"\x1b[200~/language zh-CN\x1b[201~\r", "Enter 发");
    until(b"\x1b[200~/language en\x1b[201~\r", "Send");
    until(b"check\r", "Waiting");
    started.recv_timeout(Duration::from_secs(4)).unwrap();
    // A differential redraw may skip the unchanged space after "queued"
    // with a cursor move, even though the visible line is continuous.
    let queued = until(b"\x1b[200~say test-secret\x1b[201~\r", "say [redacted]");
    assert!(queued.contains("queued"));
    release.send(()).unwrap();
    until(b"", "Worked for");
    let expanded = until(b"\x0f", "initial answer");
    assert!(!expanded.contains("Trace"));
    until(b"\x0f", "\x1b[28;3H");
    let restored = until(b"\x04", "\x1b[?1049l");
    for mode in ["1006", "2004"] {
        assert!(restored.contains(&format!("\x1b[?{mode}l")));
    }
    assert!(child.wait().unwrap().success());
    let requests = f.requests.join().unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["messages"][0]["content"], "check");
    assert_eq!(
        requests[1]["messages"][1]["content"][0]["text"],
        "initial answer"
    );
    assert_eq!(requests[1]["messages"][2]["content"], "say test-secret");
    let mut flags = std::mem::MaybeUninit::uninit();
    unsafe {
        assert_eq!(libc::tcgetattr(slave.as_raw_fd(), flags.as_mut_ptr()), 0);
        assert_ne!(flags.assume_init().c_lflag & libc::ICANON, 0);
    }
}

#[test]
fn grep_location_flows_through_read_and_edit_recovery_into_trace() {
    let f = Fixture::new(
        vec![
            reply(json!([call(
                "g",
                "Grep",
                json!({"pattern":"target","path":"lib.rs"})
            )])),
            reply(json!([call(
                "r",
                "Read",
                json!({"path":"lib.rs","around":287,"limit":3})
            )])),
            reply(json!([call(
                "a",
                "Edit",
                json!({"path":"lib.rs","old":"target","new":"updated"})
            )])),
            reply(json!([call(
                "e",
                "Edit",
                json!({"path":"lib.rs","old":"target one","new":"updated one"})
            )])),
            reply(json!([call(
                "v",
                "Read",
                json!({"path":"lib.rs","offset":287,"limit":1})
            )])),
            answer(),
        ],
        8,
    );
    let path = f.root.path().join("lib.rs");
    let prefix = "padding\n".repeat(286);
    fs::write(&path, format!("{prefix}target one\ntarget two\nlast")).unwrap();
    let out = f.cmd().arg("change").output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"done\n");
    assert_eq!(
        fs::read_to_string(path).unwrap(),
        format!("{prefix}updated one\ntarget two\nlast")
    );
    let log = f.rows();
    let requests = f.requests.join().unwrap();
    let schema = &requests[0]["tools"][1]["input_schema"]["properties"];
    assert_eq!(schema["around"]["minimum"], 1);
    assert_eq!(schema["byte_offset"]["minimum"], 0);
    assert_eq!(schema["limit"]["maximum"], 2000);
    let results: Vec<_> = log.iter().filter(|r| r["type"] == "tool_result").collect();
    assert_eq!(results.len(), 5);
    for (i, r) in results.iter().enumerate() {
        let delivered = &requests[i + 1]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["content"][0];
        assert_eq!(delivered["content"], r["output"]);
        assert_eq!(delivered["is_error"], i == 2);
    }
    assert_eq!(
        results[0]["output"],
        "lib.rs:287:target one\nlib.rs:288:target two\n"
    );
    assert_eq!(
        results[1]["output"],
        "[Lines 286-288. Target: 287.]\n\npadding\ntarget one\ntarget two\n"
    );
    assert!(results[2]["output"]
        .as_str()
        .unwrap()
        .contains("lines 287, 288"));
    assert_eq!(results[3]["output"], "Updated lib.rs at line 287.");
    assert_eq!(results[3]["change"]["line"], 287);
    assert_eq!(results[4]["output"], "updated one\n");
}
