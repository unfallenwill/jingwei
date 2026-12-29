const CORE: &str = include_str!("system.md");

const WORKSPACE: &str = "Work only in the current workspace. Respect its instructions and preserve unrelated work. \
Glob finds files, Grep searches text, Read retrieves text, and Edit creates files or replaces exact text. \
Read existing material before editing it and verify changes by reading the affected passages. \
You cannot run commands, builds, or tests. Never claim to have run them. \
Use the user's language unless they request another.";

const TUI: &str = "The user is working in an interactive terminal. The conversation renders Markdown as you write. An expandable summary above your final answer lets the user inspect public progress, tool inputs and results inline. \
Give each tool call a short public description of its purpose in the user's language. Reserve progress messages for goals, findings and changes of direction. \
They can interrupt or send a follow-up. A follow-up reaches you on the next turn, after the current batch of tools has finished.";

const PLAIN: &str = "This run is non-interactive. Only your final answer goes to standard output. \
Tool progress and errors go to standard error. The user cannot send follow-ups during this run.";

pub(super) fn for_run(mode: &str, instructions: &str) -> String {
    let interface: &[&str] = match mode {
        "tui" => &[TUI],
        "plain" => &[PLAIN],
        _ => &[],
    };
    compose(interface, instructions)
}

pub(super) fn id(instructions: &str) -> String {
    // A session can span both interfaces. RunStart records the choice for each run.
    crate::digest(compose(&[TUI, PLAIN], instructions).as_bytes())
}

fn compose(interfaces: &[&str], instructions: &str) -> String {
    let mut system = format!("{CORE}\n## Working environment\n\n{WORKSPACE}");
    for interface in interfaces {
        system.push_str("\n\n");
        system.push_str(interface);
    }
    if !instructions.is_empty() {
        system.push_str("\n\n## Workspace instructions (AGENTS.md)\n\n");
        system.push_str(instructions);
    }
    system
}
