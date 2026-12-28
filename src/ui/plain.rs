use crate::app::Conversation;
use jingwei::{CancelToken, Msg, Result};

pub async fn run(mut session: Conversation, text: &str) -> Result<()> {
    eprintln!("{}", session.banner());
    let token = CancelToken::new();
    let task = session.run(text, "plain", &token, &|m| match m {
        Msg::Tool { name, summary, .. } => eprintln!("{name} {summary}"),
        Msg::Note { text, .. } => eprintln!("{text}"),
        _ => (),
    });
    tokio::pin!(task);
    let answer = tokio::select! {
        r=&mut task=>r?,
        _=tokio::signal::ctrl_c()=>{token.cancel();task.await?}
    };
    println!("{answer}");
    Ok(())
}
