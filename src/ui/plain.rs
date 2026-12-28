use crate::app::{Conversation, Event};
use jingwei::{CancelToken, Record, Result};

pub async fn run(mut session: Conversation, text: &str) -> Result<()> {
    eprintln!("{}", session.banner());
    let token = CancelToken::new();
    let calls = std::sync::Mutex::new(std::collections::HashMap::new());
    let display = |event| {
        let Event::Record(e) = event else { return };
        match &e.record {
            Record::Response { content, .. } => {
                let mut calls = calls.lock().unwrap();
                calls.clear();
                for v in content.iter().filter(|v| v["type"] == "tool_use") {
                    calls.insert(
                        v["id"].as_str().unwrap_or_default().to_owned(),
                        jingwei::trace::tool_label(v),
                    );
                }
            }
            Record::ToolResult { id, status, .. } => {
                if let Some(label) = calls.lock().unwrap().remove(id) {
                    eprintln!("{label} ({status})")
                }
            }
            Record::Trim { .. } => eprintln!("Trimmed earlier messages to fit context"),
            _ => (),
        }
    };
    let task = session.run(text, "plain", None, &token, &display);
    tokio::pin!(task);
    let answer = tokio::select! {
        r=&mut task=>r?,
        _=tokio::signal::ctrl_c()=>{token.cancel();task.await?}
    };
    println!("{answer}");
    Ok(())
}
