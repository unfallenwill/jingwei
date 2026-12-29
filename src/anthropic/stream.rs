use super::*;

#[derive(Default)]
pub(super) struct Decoder {
    blocks: Vec<Value>,
    partial: String,
    open: bool,
    done: bool,
    usage: serde_json::Map<String, Value>,
    reason: String,
}
impl Decoder {
    pub fn push(&mut self, v: Value, show: &Show<'_>) -> Result<()> {
        let invalid = || Error::Msg("invalid Anthropic stream".into());
        let index = v["index"].as_u64().unwrap_or(0) as usize;
        match v["type"].as_str() {
            Some("message_start" | "message_delta") => {
                let usage = if v["type"] == "message_start" {
                    &v["message"]["usage"]
                } else {
                    &v["usage"]
                };
                if let Some(values) = usage.as_object() {
                    self.usage.extend(values.clone());
                }
                if let Some(s) = v["delta"]["stop_reason"].as_str() {
                    self.reason = s.to_owned()
                }
            }
            Some("content_block_start") => {
                if self.open || index != self.blocks.len() {
                    return Err(invalid());
                }
                let block = &v["content_block"];
                if !block.is_object() {
                    return Err(invalid());
                }
                if block["type"] == "thinking" {
                    show(Progress::Thinking)
                } else if block["type"] == "text" {
                    // Match the line break between public blocks in the recorded answer.
                    if self.blocks.iter().any(|b| b["type"] == "text") {
                        show(Progress::Text("\n".into()));
                    }
                    if let Some(text) = block["text"].as_str() {
                        show(Progress::Text(text.into()))
                    }
                }
                self.blocks.push(block.clone());
                self.open = true;
            }
            Some("content_block_delta" | "content_block_stop") => {
                if !self.open {
                    return Err(invalid());
                }
                let b = self.blocks.get_mut(index).ok_or_else(invalid)?;
                if v["type"] == "content_block_stop" {
                    if !self.partial.is_empty() {
                        b["input"] = serde_json::from_str(&self.partial)?;
                        self.partial.clear()
                    }
                    self.open = false;
                } else {
                    let d = &v["delta"];
                    if let Some(s) = d["partial_json"].as_str() {
                        self.partial.push_str(s)
                    }
                    for k in ["text", "thinking", "signature"] {
                        if let Some(s) = d[k].as_str() {
                            if k == "text" && b["type"] == "text" {
                                show(Progress::Text(s.into()))
                            }
                            if b[k].is_null() {
                                b[k] = json!("")
                            }
                            let Value::String(value) = &mut b[k] else {
                                return Err(invalid());
                            };
                            value.push_str(s)
                        }
                    }
                }
            }
            Some("message_stop") => self.done = true,
            Some("error") => return Err(Error::Msg("Anthropic stream error".into())),
            _ => (),
        }
        Ok(())
    }
    pub fn finish(self) -> Result<Response> {
        if !self.done || self.open {
            return Err(Error::Msg("incomplete Anthropic stream".into()));
        }
        Ok(Response {
            content: self.blocks,
            usage: Value::Object(self.usage),
            stop_reason: self.reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_block_boundaries_match_the_recorded_markdown() {
        let mut d = Decoder::default();
        let preview = std::sync::Mutex::new(String::new());
        for event in [
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"## Title"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"thinking","text":"private"}}),
            json!({"type":"content_block_delta","index":1,"delta":{"text":"hidden"}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"content_block_start","index":2,"content_block":{"type":"text","text":"**bo"}}),
            json!({"type":"content_block_delta","index":2,"delta":{"text":"ld**"}}),
        ] {
            d.push(event, &|p| {
                if let Progress::Text(part) = p {
                    preview.lock().unwrap().push_str(&part)
                }
            })
            .unwrap();
        }
        assert_eq!(preview.into_inner().unwrap(), "## Title\n**bold**");
    }
    #[test]
    fn streamed_usage_signatures_and_final_answer() {
        let mut d = Decoder::default();
        for v in [
            json!({"type":"message_start","message":{"usage":{"input_tokens":12}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"thinking":"abc"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"signature":"sig"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":1,"delta":{"text":"answer"}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"message_delta","usage":{"output_tokens":7},"delta":{"stop_reason":"end_turn"}}),
            json!({"type":"message_stop"}),
        ] {
            d.push(v, &|_| {}).unwrap()
        }
        let r = d.finish().unwrap();
        assert_eq!(r.content[0]["signature"], "sig");
        assert_eq!(r.content[1]["text"], "answer");
        assert_eq!(r.usage, json!({"input_tokens":12,"output_tokens":7}));
    }
}
