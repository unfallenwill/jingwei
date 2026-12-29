//! Drive the public Agent interface against the same HTTP fixture as the CLI.
use super::{answer, call, reply, Fixture};
use jingwei::{
    input_channel, session, trace::Sequence, Agent, CancelToken, Progress, Record, Settings, Status,
};
use serde_json::json;

fn settings(f: &Fixture) -> Settings {
    Settings::load(&f.home.path().join(".jingwei/settings.json")).unwrap()
}

fn agent(f: &Fixture) -> Agent {
    let config = settings(f).resolve("main/model-a", None).unwrap();
    Agent::new(f.root.path(), &config).unwrap()
}

fn tools() -> (u16, String) {
    reply(json!([
        call("1", "Glob", json!({"pattern":"**/*.rs"})),
        call("2", "Glob", json!({"pattern":"**/*.md"})),
    ]))
}

#[tokio::test]
async fn messages_during_request_and_tools_follow_the_whole_batch_in_fifo_order() {
    let (tx, inbox) = input_channel();
    let ui = tx.clone();
    let f = Fixture::on_request(vec![tools(), answer()], 2, move |request| {
        // The server holds the response until the message has been submitted.
        if request == 1 {
            ui.send("first".into()).unwrap();
        }
    });
    let mut records = vec![];
    let answer = agent(&f)
        .run(
            "task",
            "tui",
            Some(inbox),
            &CancelToken::new(),
            &|p| {
                if let Progress::ToolStarted(_) = p {
                    tx.send("again".into()).unwrap();
                }
            },
            &mut |record| {
                records.push(serde_json::to_value(record).unwrap());
                Ok(())
            },
        )
        .await
        .unwrap();
    assert_eq!(answer, "done");
    assert!(tx.send("late".into()).is_err());
    let requests = f.requests.join().unwrap();
    assert_eq!(
        requests[0]["messages"],
        json!([{"role":"user","content":"task"}])
    );
    let messages = requests[1]["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 6);
    assert_eq!(messages[1]["content"][0]["type"], "tool_use");
    assert_eq!(messages[2]["content"][0]["tool_use_id"], "1");
    assert_eq!(messages[2]["content"][1]["tool_use_id"], "2");
    assert_eq!(
        &messages[3..],
        &[
            json!({"role":"user","content":"first"}),
            json!({"role":"user","content":"again"}),
            json!({"role":"user","content":"again"}),
        ]
    );
    let types: Vec<_> = records
        .iter()
        .map(|v| v["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        types,
        [
            "run_start",
            "user_message",
            "request",
            "response",
            "tool_result",
            "tool_result",
            "user_message",
            "user_message",
            "user_message",
            "request",
            "response",
            "run_end",
        ]
    );
    assert_eq!(records[0], json!({"type":"run_start","mode":"tui"}));
    assert_eq!(records[1], json!({"type":"user_message","input":"task"}));
    assert_eq!(records[6], json!({"type":"user_message","input":"first"}));
}

#[tokio::test]
async fn retry_keeps_its_body_and_a_text_answer_can_continue_in_the_same_run() {
    let f = Fixture::new(
        vec![
            (429, "{}".into()),
            reply(json!([{"type":"text","text":"earlier answer"}])),
            answer(),
            answer(),
        ],
        2,
    );
    let (tx, inbox) = input_channel();
    let mut agent = agent(&f);
    let mut sequence = Sequence::resume(None);
    let keys = settings(&f).redactor();
    let root = f.root.path().canonicalize().unwrap();
    let dir = session::directory(&f.home.path().join(".jingwei"), &root);
    let mut log = session::Session::create(
        &dir,
        &root,
        keys.clone(),
        agent.config(),
        &agent.prompt_id(),
    )
    .unwrap();
    let result = agent
        .run(
            "task",
            "tui",
            Some(inbox),
            &CancelToken::new(),
            &|p| {
                if let Progress::Retrying { .. } = p {
                    tx.send("translate test-secret".into()).unwrap();
                }
            },
            &mut |record| log.write(&sequence.entry(record, &keys)),
        )
        .await
        .unwrap();
    assert_eq!(result, "done");
    drop(log);
    let rows = f.rows();
    assert!(rows[1..].iter().all(|e| e["run_id"] == 1));
    let end = rows.last().unwrap();
    assert_eq!(end["type"], "run_end");
    assert_eq!(end["steps"], 2);
    assert_eq!(end["status"], "completed");
    let next = f.cmd().args(["--continue", "next"]).output().unwrap();
    assert!(
        next.status.success(),
        "{}",
        String::from_utf8_lossy(&next.stderr)
    );
    assert_eq!(f.rows().last().unwrap()["run_id"], 2);
    assert!(!String::from_utf8_lossy(&next.stderr).contains("instructions changed"));

    let requests = f.requests.join().unwrap();
    assert_eq!(requests[0], requests[1]);
    assert_eq!(requests[0]["system"], requests[2]["system"]);
    let tui = requests[0]["system"].as_str().unwrap();
    let plain = requests[3]["system"].as_str().unwrap();
    assert!(
        tui.contains("expandable")
            && tui.contains("above your final answer")
            && !tui.contains("standard output")
    );
    assert!(plain.contains("standard output") && !plain.contains("expandable"));
    for prompt in [tui, plain] {
        assert!(prompt.starts_with(include_str!("../../src/agent/system.md").trim_end()));
        assert!(!prompt.contains("AGENTS.md"));
    }
    assert_eq!(
        requests[2]["messages"],
        json!([
            {"role":"user","content":"task"},
            {"role":"assistant","content":[{"type":"text","text":"earlier answer"}]},
            {"role":"user","content":"translate test-secret"}
        ])
    );
    assert_eq!(
        requests[3]["messages"][2]["content"],
        "translate [redacted]"
    );
    assert_eq!(requests[3]["messages"][4]["content"], "next");
}

#[tokio::test]
async fn unfinished_input_expires_on_cancel_failure_and_turn_limit() {
    for (first, expected) in [
        (tools(), Status::Cancelled),
        ((400, "{}".into()), Status::Failed),
        (answer(), Status::MaxTurns),
    ] {
        let (tx, inbox) = input_channel();
        let ui = tx.clone();
        let f = Fixture::on_request(vec![first, answer()], 1, move |request| {
            if request == 1 {
                ui.send("only for A".into()).unwrap();
            }
        });
        let mut agent = agent(&f);
        let token = CancelToken::new();
        let mut end = None;
        let result = agent
            .run(
                "A",
                "tui",
                Some(inbox),
                &token,
                &|p| {
                    if matches!(p, Progress::ToolStarted(_)) {
                        token.cancel();
                    }
                },
                &mut |r| {
                    match r {
                        Record::UserMessage { input } => assert_eq!(input, "A"),
                        Record::RunEnd { status, .. } => {
                            assert!(tx.send("late".into()).is_err());
                            end = Some(*status);
                        }
                        _ => (),
                    }
                    Ok(())
                },
            )
            .await;
        assert!(result.is_err());
        assert_eq!(end, Some(expected));

        let (_tx, next) = input_channel();
        agent
            .run(
                "B",
                "tui",
                Some(next),
                &CancelToken::new(),
                &|_| {},
                &mut |_| Ok(()),
            )
            .await
            .unwrap();
        let requests = f.requests.join().unwrap();
        let messages = requests[1]["messages"].as_array().unwrap();
        assert_eq!(messages.last().unwrap()["content"], "B");
        assert!(!messages.iter().any(|m| m["content"] == "only for A"));
    }
}
