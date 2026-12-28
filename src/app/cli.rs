use clap::Parser;

#[derive(Parser)]
#[command(
    version,
    about = "jingwei — start the TUI, or run one task from arguments or stdin"
)]
pub(crate) struct Args {
    /// Select provider/model for this process
    #[arg(long)]
    pub model: Option<String>,
    /// Select effort (off, minimal, low, medium, high, xhigh, max)
    #[arg(long)]
    pub effort: Option<jingwei::Effort>,
    /// List session IDs for this workspace, newest first
    #[arg(long,conflicts_with_all=["resume","latest","no_session","task","model","effort"])]
    pub list: bool,
    /// Resume a session in this workspace
    #[arg(long, value_name = "ID", conflicts_with = "latest")]
    pub resume: Option<String>,
    /// Resume the latest session in this workspace
    #[arg(long = "continue")]
    pub latest: bool,
    /// Keep the session and input history in memory
    #[arg(long,conflicts_with_all=["resume","latest"])]
    pub no_session: bool,
    /// Run one task and exit
    pub task: Vec<String>,
}
