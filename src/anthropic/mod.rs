mod stream;
mod transport;
use crate::{
    message::{Msg, Show, Usage},
    CancelToken, Error, ModelConfig, Result,
};
use serde_json::{json, Value};
use std::sync::Arc;

pub(crate) struct Response {
    pub content: Vec<Value>,
    pub usage: Value,
    pub stop_reason: String,
}

pub(crate) fn body(p: &ModelConfig, system: &str, messages: &[Value]) -> Value {
    let mut body = json!({"model":p.model,"max_tokens":p.max_tokens,"stream":true,
        "system":system,"messages":messages});
    if let Some(e) = &p.wire_effort {
        body["output_config"] = json!({"effort":e});
    }
    if let Some(v) = &p.thinking {
        body["thinking"] = v.clone()
    }
    if let Some(v) = &p.cache_control {
        body["cache_control"] = v.clone()
    }
    body
}

pub(crate) async fn request(
    p: &ModelConfig,
    body: Arc<Vec<u8>>,
    token: &CancelToken,
    show: &Show<'_>,
) -> std::result::Result<Response, (Error, bool)> {
    let (tx, mut rx) = tokio::sync::mpsc::channel(32);
    let p = p.clone();
    let mut job = tokio::task::spawn_blocking(move || transport::post(&p, &body, tx));
    let mut stream = stream::Decoder::default();
    loop {
        tokio::select! {
            biased;
            _=token.cancelled()=>return Err((Error::Interrupted,false)),
            item=rx.recv()=>match item{
                Some(v)=>stream.push(v,show).map_err(|e|(e,false))?,
                None=>break
            },
        }
    }
    let result = tokio::select! {
        _=token.cancelled()=>return Err((Error::Interrupted,false)),
        r=&mut job=>r.map_err(|_|(Error::Msg("HTTP worker failed".into()),false))??
    };
    let response = match result {
        Some(v) => {
            let content = v["content"]
                .as_array()
                .cloned()
                .ok_or_else(|| (Error::Msg("missing response content".into()), false))?;
            for block in &content {
                stream::display(block, show)
            }
            Response {
                content,
                usage: v["usage"].clone(),
                stop_reason: v["stop_reason"].as_str().unwrap_or_default().to_owned(),
            }
        }
        None => stream.finish().map_err(|e| (e, false))?,
    };
    show(Msg::Usage(Usage::from_value(&response.usage)));
    Ok(response)
}
