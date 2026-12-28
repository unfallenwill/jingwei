use super::*;
use std::{
    io::{BufRead, BufReader},
    time::Duration,
};
use tokio::sync::mpsc::Sender;

pub(super) fn post(
    config: &ModelConfig,
    body: &[u8],
    tx: Sender<Value>,
) -> std::result::Result<Option<Value>, (Error, bool)> {
    let url = format!("{}/v1/messages", config.base_url.trim_end_matches('/'));
    let client = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(120))
        .timeout_write(Duration::from_secs(30))
        .redirects(0)
        .build();
    let response = match client
        .post(&url)
        .set("x-api-key", &config.api_key)
        .set("anthropic-version", "2023-06-01")
        .set("Content-Type", "application/json")
        .send_bytes(body)
    {
        Ok(r) if r.status() == 200 => r,
        Ok(r) | Err(ureq::Error::Status(_, r)) => {
            let status = r.status();
            return Err((
                Error::Msg(format!("Anthropic HTTP {status}")),
                matches!(status, 408 | 429 | 500..=599),
            ));
        }
        Err(ureq::Error::Transport(e)) => {
            return Err((Error::Msg(format!("HTTP transport: {:?}", e.kind())), true))
        }
    };
    let invalid = || {
        (
            Error::Msg("invalid or incomplete Anthropic response".into()),
            false,
        )
    };
    if response.content_type() == "application/json" {
        return response.into_json().map(Some).map_err(|_| invalid());
    }
    for line in BufReader::new(response.into_reader()).lines() {
        let line = line.map_err(|_| invalid())?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let v: Value = serde_json::from_str(data).map_err(|_| invalid())?;
        let end = v["type"] == "message_stop";
        if tx.blocking_send(v).is_err() || end {
            break;
        }
    }
    Ok(None)
}
