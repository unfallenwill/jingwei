//! A single Anthropic Messages agent. Frontends live in the binary.
mod agent;
mod anthropic;
mod cancel;
pub mod session;
mod settings;
mod tools;
pub mod trace;

pub use agent::{input_channel, Agent, InputReceiver, InputSender};
pub use cancel::CancelToken;
pub use settings::{Effort, ModelConfig, Redactor, Settings};
pub use trace::{Entry, Progress, Record, Status, Usage};

#[derive(Debug)]
pub enum Error {
    Msg(String),
    Interrupted,
    MaxTurns,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Msg(s) => f.write_str(s),
            Self::Interrupted => f.write_str("cancelled"),
            Self::MaxTurns => f.write_str("maximum model turns reached"),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Msg(e.to_string())
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Msg(e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;

fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}
