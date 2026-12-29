//! Coordinate UI events, session commands and task lifetime.
mod conversation;
mod input;
mod markdown;
mod model;
mod terminal;
mod theme;
mod update;
mod view;

use crate::app::{AppConfig, Conversation};
use crate::ui::{ChannelSink, Msg, Sev};
use input::{detect_completion, set_completion};
use model::{App, CompletionItem, CompletionKind};
use std::io;
use std::sync::Arc;
use std::time::Instant;
use terminal::Screen;
use theme::tr;
use tokio::sync::Mutex as AsyncMutex;
use update::{update as step, Action, Ev};

// Dropping the worker must wake the UI even if the future unwinds.
struct CompletionSignal(ChannelSink, Option<String>);
impl Drop for CompletionSignal {
    fn drop(&mut self) {
        self.0.show(Msg::TaskEnd(self.1.take()));
    }
}

struct RunHandle {
    scope: jingwei::CancelToken,
    job: tokio::task::JoinHandle<()>,
    input: jingwei::InputSender,
}

impl RunHandle {
    /// Reap the coroutine after it signalled `TaskEnd`. Its panic (dev
    /// builds; release aborts the process) becomes a visible error row
    /// instead of silence.
    async fn reap(self, sink: &ChannelSink) {
        if let Err(e) = self.job.await {
            sink.show(Msg::Note {
                sev: Sev::Err,
                text: format!("{} · {e}", tr("agent task panicked", "任务异常终止")),
            });
        }
    }
}

pub async fn run(cfg: Arc<AppConfig>, mut conversation: Conversation) -> crate::Result<()> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let sink = ChannelSink::new(tx);
    let mut app = App::new();
    let filter_preview = cfg.preview_filter();
    app.rows.push(model::Row::Line(format!(
        "◆ jingwei {}  ·  {}",
        env!("CARGO_PKG_VERSION"),
        cfg.root.display()
    )));
    set_model(&mut app, &mut conversation);
    let mut save = cfg.persistent();
    if save {
        match load_history() {
            Ok(history) => app.input.history = history,
            Err(e) => {
                save = false;
                app.rows.push(model::Row::Note(
                    Sev::Warn,
                    format!(
                        "{} · {e}",
                        tr(
                            "History unavailable, leaving it unchanged",
                            "无法读取输入历史，已保留原文件"
                        )
                    ),
                ));
            }
        }
        app.input.hist_pos = app.input.history.len()
    }
    let session = Arc::new(AsyncMutex::new(conversation));
    let mut run: Option<RunHandle> = None;
    let mut screen = Screen::new()?;
    // only now does anything else read stdin
    let mut events = key_channel();
    let mut tick = tokio::time::interval(model::TICK);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // the clock the ticks carry: measured, so a busy loop that skipped
    // ticks still bills the time it actually took
    let mut clock = Instant::now();

    // Input and resize bypass the frame budget. Coalesce only background bursts.
    let mut dirty = true;
    let mut immediate = true;
    let mut next_frame = tokio::time::Instant::now();
    let outcome = loop {
        if app.quit {
            break Ok(());
        }
        if dirty && (immediate || tokio::time::Instant::now() >= next_frame) {
            if let Err(e) = screen.draw(&mut app) {
                break Err(e.into());
            }
            dirty = false;
            immediate = false;
            next_frame = tokio::time::Instant::now() + std::time::Duration::from_micros(33_334);
        }
        tokio::select! {
            _ = tokio::time::sleep_until(next_frame), if dirty => {}
            maybe = events.recv() => {
                use crossterm::event::Event;
                let event = match maybe {
                    Some(Event::Key(k)) => Ev::Key(k),
                    Some(Event::Mouse(m)) if m.kind == crossterm::event::MouseEventKind::Moved => continue,
                    Some(Event::Mouse(m)) => Ev::Mouse(m),
                    Some(Event::Paste(p)) => Ev::Paste(p),
                    Some(Event::Resize(..)) => {dirty = true; immediate = true; continue;},
                    Some(_) => continue,
                    None => break Ok(()),
                };
                dirty = true;
                immediate = true;
                let was_working = app.working();
                let action = edit(&mut app, event, &cfg);
                handle(action, &cfg, &session, &mut run, &sink, &mut app);
                if !was_working && app.working() {
                    clock = Instant::now();
                    tick.reset();
                }
            }
            Some(first) = rx.recv() => {
                dirty = true;
                // Batch bursts without starving input. Never reorder records.
                for m in std::iter::once(first).chain(std::iter::from_fn(|| rx.try_recv().ok())).take(64) {
                    if matches!(m, Msg::TaskEnd(_)) {
                        if let Some(a) = run.take() { a.reap(&sink).await; }
                    }
                    step(&mut app, Ev::Msg(m));
                }
                if let Some(task) = &mut app.status.task {
                    filter_preview(&mut task.preview);
                }
            }
            _ = tick.tick(), if app.working() => {
                dirty = true;
                let now = Instant::now();
                step(&mut app, Ev::Tick(now - clock));
                clock = now;
            }
        }
    };
    // Restore the terminal before waiting for cancellation and saving history.
    drop(screen);
    if let Some(a) = run.take() {
        a.scope.cancel(); // don't leave a coroutine carrying stones behind
        a.reap(&sink).await;
    }
    if save {
        cfg.redact_inputs(&mut app.input.history);
        if let Err(e) = save_history(&app.input.history) {
            eprintln!("warning: history not saved: {e}")
        }
    }
    outcome
}

fn set_model(app: &mut App, session: &mut Conversation) {
    app.info = model::Info {
        model: session.name(),
        effort: session.effort(),
        context_limit: session.context_size(),
    };
    conversation::restore(app, session.header(), std::mem::take(&mut session.history));
    if session.in_memory() {
        app.rows.push(model::Row::Summary(
            tr("Session in memory", "会话仅保存在内存中").into(),
        ));
    }
    if session.warning {
        app.rows.push(model::Row::Note(
            Sev::Warn,
            tr(
                "Interrupted session, verify unfinished edits",
                "会话曾中断，请检查未确认的修改",
            )
            .into(),
        ));
    }
    if session.instructions_changed() {
        app.rows.push(model::Row::Summary(
            tr("Instructions changed", "指令已更新").into(),
        ));
    }
}

fn handle(
    action: Action,
    cfg: &AppConfig,
    session: &Arc<AsyncMutex<Conversation>>,
    run: &mut Option<RunHandle>,
    sink: &ChannelSink,
    app: &mut App,
) {
    let line = match action {
        Action::Submit(line) => line,
        Action::Copy(text) => {
            if let Err(e) = crossterm::execute!(
                io::stdout(),
                crossterm::clipboard::CopyToClipboard::to_clipboard_from(text)
            ) {
                sink.show(Msg::Note {
                    sev: Sev::Warn,
                    text: format!("{} · {e}", tr("Copy failed", "复制失败")),
                });
            }
            return;
        }
        Action::Cancel => {
            if let Some(a) = run {
                a.scope.cancel()
            }
            return;
        }
        Action::None => return,
    };
    if let Some(rest) = line.strip_prefix('/') {
        input::accepted(app, line.clone());
        let help = tr(
            concat!(
                "/model [provider/model] · /effort [level|default] (new session)\n",
                "/theme auto|ink|paper|terminal · /language auto|zh-CN|en · /quit\n",
                "PgUp/PgDn Scroll · End Latest · Ctrl+O Toggle tools · Ctrl+Y Copy\n",
                "Enter Send or queue · Ctrl+J Newline · Ctrl+_ Undo · Ctrl+C Stop"
            ),
            concat!(
                "/model 模型 · /effort 推理强度（更改会开启新会话）\n",
                "/theme auto|ink|paper|terminal · /language auto|zh-CN|en · /quit 退出\n",
                "PgUp/PgDn 翻页 · End 最新 · Ctrl+O 展开过程 · Ctrl+Y 复制\n",
                "Enter 发送或排队 · Ctrl+J 换行 · Ctrl+_ 撤销 · Ctrl+C 停止"
            ),
        );
        let mut words = rest.split_whitespace();
        match words.next() {
            Some("help") => sink.show(Msg::Banner(help.into())),
            Some(cmd @ ("theme" | "language")) => {
                let arg = words.next().unwrap_or("");
                let valid = words.next().is_none()
                    && if cmd == "theme" {
                        theme::palette(arg)
                    } else {
                        theme::language(arg)
                    };
                if valid {
                    app.messages.restyle();
                    sink.show(Msg::Banner(format!("/{cmd} · {arg}")));
                } else {
                    sink.show(Msg::Banner(
                        if cmd == "theme" {
                            "/theme auto|ink|paper|terminal"
                        } else {
                            "/language auto|zh-CN|en"
                        }
                        .into(),
                    ));
                }
            }
            Some("quit") => app.quit = true,
            Some(cmd @ ("model" | "effort")) => {
                let mut current = session.try_lock().expect("idle session");
                let name = current.name();
                let arg = words.next();
                if words.next().is_some() {
                    sink.show(Msg::Note {
                        sev: Sev::Err,
                        text: tr("expected one argument", "需要一个参数").into(),
                    });
                    return;
                }
                let Some(arg) = arg else {
                    let list = if cmd == "model" {
                        cfg.models()
                            .map(|m| if m == name { format!("* {m}") } else { m })
                            .collect::<Vec<_>>()
                            .join(" · ")
                    } else {
                        format!(
                            "current {} · available {} · default",
                            current.effort(),
                            cfg.levels(&name).join(", ")
                        )
                    };
                    sink.show(Msg::Banner(list));
                    return;
                };
                let (model, effort) = if cmd == "model" {
                    (arg, None)
                } else {
                    (name.as_str(), Some(arg))
                };
                match cfg.switch(&mut current, model, effort) {
                    Ok(true) => {
                        app.rows.push(model::Row::Summary(format!(
                            "{} · {}",
                            tr("New session", "新会话"),
                            current.label()
                        )));
                        set_model(app, &mut current)
                    }
                    Ok(false) => sink.show(Msg::Banner(current.label())),
                    Err(e) => sink.show(Msg::Note {
                        sev: Sev::Err,
                        text: e.to_string(),
                    }),
                }
            }
            _ => sink.show(Msg::Note {
                sev: Sev::Warn,
                text: tr("Unknown command. Try /help", "未知命令，请输入 /help").into(),
            }),
        }
        return;
    }
    let mut preview = line.clone();
    cfg.redact_inputs(std::slice::from_mut(&mut preview));
    let original = line.clone();
    if let Some(active) = run {
        if active.scope.is_cancelled() || active.input.send(line).is_err() {
            app.messages.notify();
            app.rows.push(model::Row::Note(
                Sev::Warn,
                tr(
                    "Message not delivered · task ending · draft kept",
                    "消息未送达 · 任务正在结束 · 草稿已保留",
                )
                .into(),
            ));
            return;
        }
    } else {
        step(app, Ev::Msg(Msg::TaskBegin));
        *run = Some(start_run(line, session, sink));
    }
    input::accepted(app, original);
    // Update before the event loop can process a UserMessage or TaskEnd.
    app.status.task.as_mut().unwrap().queued.push_back(preview);
}

fn start_run(
    line: String,
    session: &Arc<AsyncMutex<Conversation>>,
    sink: &ChannelSink,
) -> RunHandle {
    let scope = jingwei::CancelToken::new();
    let cancel = scope.clone();
    let (input, inbox) = jingwei::input_channel();
    let sink = sink.clone();
    let session = session.clone();
    let mut finished = CompletionSignal(sink.clone(), None);
    let job = tokio::spawn(async move {
        let result = session
            .lock()
            .await
            .run(&line, "tui", Some(inbox), &cancel, &|m| {
                sink.show(Msg::Event(m))
            })
            .await;
        // RunEnd already carries model errors. Report a separate failure only
        // when the application could not finish recording this run.
        finished.1 = result.err().map(|e| e.to_string());
        drop(finished);
    });
    RunHandle { scope, job, input }
}

// Esc, navigation and key releases must not re-open a dismissed menu.
// Only slash drafts need a snapshot for detecting same-length edits.
fn edit(app: &mut App, event: Ev, cfg: &AppConfig) -> Action {
    let before = app
        .input
        .text
        .trim_start()
        .starts_with('/')
        .then(|| app.input.text.clone());
    let action = step(app, event);
    if app.messages.is_focused()
        || app.working()
        || app.input.caret() != app.input.text.len()
        || app.input.text.contains('\n')
    {
        app.completion = None;
    } else if before.as_deref() != Some(&app.input.text) {
        refresh_completion(app, cfg);
    }
    action
}

fn refresh_completion(app: &mut App, cfg: &AppConfig) {
    let Some((kind, prefix)) = detect_completion(&app.input.text) else {
        app.completion = None;
        return;
    };
    let candidates = match kind {
        CompletionKind::Command => ["quit", "help", "model", "effort", "theme", "language"]
            .into_iter()
            .filter(|s| s.starts_with(&prefix))
            .map(|s| CompletionItem {
                insert: s.into(),
                label: format!("/{s}"),
                description: match s {
                    "theme" => tr("change theme", "切换主题"),
                    "language" => tr("change language", "切换语言"),
                    "model" => tr("switch model (new session)", "切换模型（新会话）"),
                    "effort" => tr("change effort (new session)", "调整推理强度（新会话）"),
                    "help" => tr("show help", "查看帮助"),
                    _ => tr("leave session", "退出精卫"),
                }
                .into(),
                trailing_space: matches!(s, "model" | "effort" | "language" | "theme"),
            })
            .collect(),
        CompletionKind::ModelArg
        | CompletionKind::EffortArg
        | CompletionKind::ThemeArg
        | CompletionKind::LanguageArg => {
            let items: Vec<String> = if kind == CompletionKind::ThemeArg {
                ["auto", "ink", "paper", "terminal"]
                    .map(String::from)
                    .to_vec()
            } else if kind == CompletionKind::LanguageArg {
                ["auto", "zh-CN", "en"].map(String::from).to_vec()
            } else if kind == CompletionKind::ModelArg {
                cfg.models().collect()
            } else {
                cfg.levels(&app.info.model)
                    .into_iter()
                    .chain(["default"])
                    .map(String::from)
                    .collect()
            };
            items
                .into_iter()
                .filter(|s| s.starts_with(&prefix))
                .map(|s| CompletionItem {
                    label: s.clone(),
                    insert: s,
                    description: String::new(),
                    trailing_space: false,
                })
                .collect()
        }
    };
    set_completion(app, kind, &prefix, candidates)
}
fn load_history() -> io::Result<Vec<String>> {
    let Some(dir) = crate::app::home() else {
        return Ok(Vec::new());
    };
    match std::fs::read(dir.join("history.json")) {
        Ok(bytes) => {
            let mut history: Vec<String> = serde_json::from_slice(&bytes)?;
            for line in &mut history {
                *line = crate::ui::clean_line(line);
            }
            Ok(history)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(vec![]),
        Err(e) => Err(e),
    }
}

fn save_history(history: &[String]) -> io::Result<()> {
    if let Some(dir) = crate::app::home() {
        let tmp = tempfile::NamedTempFile::new_in(&dir)?;
        serde_json::to_writer(&tmp, history)?;
        tmp.persist(dir.join("history.json"))?;
    }
    Ok(())
}

/// Terminal events on their own thread: crossterm's blocking `read()` is a
/// syscall, and syscalls don't suspend coroutines — so the reader gets a
/// thread and the event loop receives through a channel, exactly like the
/// SSE lines of a streamed response. Losing the receiver just ends the
/// thread; quitting never waits on a keystroke.
fn key_channel() -> tokio::sync::mpsc::UnboundedReceiver<crossterm::event::Event> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    std::thread::spawn(move || {
        // a read error ends the thread exactly like the receiver leaving
        while let Ok(ev) = crossterm::event::read() {
            if tx.send(ev).is_err() {
                break; // the event loop is gone
            }
        }
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn enter_before_a_buffered_task_end_warns_and_keeps_history() {
        use crossterm::event::{KeyCode, KeyEvent};

        let root = tempfile::tempdir().unwrap();
        let cfg = AppConfig {
            settings: serde_json::from_str(include_str!("../../../settings.example.json")).unwrap(),
            root: root.path().into(),
            directory: None,
        };
        let model = cfg
            .settings
            .resolve(&cfg.settings.default_model, None)
            .unwrap();
        let session = Arc::new(AsyncMutex::new(cfg.open(&model, None).unwrap()));
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ChannelSink::new(tx);
        let mut app = App::new();
        step(&mut app, Ev::Msg(Msg::TaskBegin));
        let (input, inbox) = jingwei::input_channel();
        let mut run = Some(RunHandle {
            scope: jingwei::CancelToken::new(),
            job: tokio::spawn(async {}),
            input,
        });
        drop(inbox);
        sink.show(Msg::TaskEnd(None));

        // Both channels are ready and select! picks the keyboard first.
        edit(&mut app, Ev::Paste("too late".into()), &cfg);
        let action = edit(&mut app, Ev::Key(KeyEvent::from(KeyCode::Enter)), &cfg);
        handle(action, &cfg, &session, &mut run, &sink, &mut app);
        run.unwrap().reap(&sink).await;
        step(&mut app, Ev::Msg(rx.try_recv().unwrap()));
        assert!(app
            .rows
            .iter()
            .any(|r| matches!(r, model::Row::Note(Sev::Warn, t) if t.contains("not delivered"))));
        assert_eq!(app.input.text, "too late");
        assert_eq!(app.input.cursor, 8);
        assert!(app.input.history.is_empty());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn effort_completion_and_switch_use_current_model() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("settings.json");
        let mut v: serde_json::Value =
            serde_json::from_str(include_str!("../../../settings.example.json")).unwrap();
        v["providers"]["main"]["models"]["YOUR_MODEL"]["thinking_level_map"] =
            serde_json::json!({"low":null,"max":"high"});
        std::fs::write(&path, v.to_string()).unwrap();
        let cfg = AppConfig {
            settings: jingwei::Settings::load(&path).unwrap(),
            root: tmp.path().into(),
            directory: None,
        };
        let m = cfg
            .settings
            .resolve(&cfg.settings.default_model, None)
            .unwrap();
        let mut current = cfg.open(&m, None).unwrap();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ChannelSink::new(tx);
        let mut app = App::new();
        set_model(&mut app, &mut current);
        let session = Arc::new(AsyncMutex::new(current));
        app.input.text = "/effort ".into();
        app.input.cursor = app.input.text.len();
        refresh_completion(&mut app, &cfg);
        let choices = app
            .completion
            .unwrap()
            .candidates
            .into_iter()
            .map(|c| c.insert)
            .collect::<Vec<_>>();
        assert_eq!(
            choices,
            ["off", "minimal", "medium", "high", "max", "default"]
        );
        app.completion = None;
        for (cmd, expected) in [("low", "high"), ("max", "max"), ("default", "high")] {
            handle(
                Action::Submit(format!("/effort {cmd}")),
                &cfg,
                &session,
                &mut None,
                &sink,
                &mut app,
            );
            assert_eq!(app.info.effort, expected);
        }
    }

    #[test]
    fn run_handle_reap_surfaces_a_panicking_join_as_an_error_note() {
        // the test of the `if let Err(e) = self.job.await` arm: a spawned
        // task that panics comes back as JoinError, which reap turns into
        // an error note instead of letting the error fall silent
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ChannelSink::new(tx);
        let scope = jingwei::CancelToken::new();
        crate::test_util::block_on(async move {
            let handle = tokio::spawn(async { panic!("intentional") });
            let a = RunHandle {
                scope,
                job: handle,
                input: jingwei::input_channel().0,
            };
            a.reap(&sink).await;
        });
        let got = rx.try_recv().expect("a note must be emitted on panic");
        assert!(matches!(got, Msg::Note { sev: Sev::Err, ref text } if text.contains("panicked")));
    }

    #[test]
    fn run_handle_reap_is_silent_on_a_clean_join() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ChannelSink::new(tx);
        let scope = jingwei::CancelToken::new();
        crate::test_util::block_on(async move {
            let handle = tokio::spawn(async { /* fine */ });
            let a = RunHandle {
                scope,
                job: handle,
                input: jingwei::input_channel().0,
            };
            a.reap(&sink).await;
        });
        assert!(rx.try_recv().is_err(), "no note on a clean join");
    }

    #[test]
    fn worker_unwind_wakes_ui_before_reaping() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sink = ChannelSink::new(tx);
        crate::test_util::block_on(async move {
            let signal = CompletionSignal(sink.clone(), None);
            let job = tokio::spawn(async move {
                let _guard = signal;
                panic!("worker")
            });
            let run = RunHandle {
                scope: jingwei::CancelToken::new(),
                job,
                input: jingwei::input_channel().0,
            };
            tokio::task::yield_now().await;
            assert!(matches!(rx.try_recv(), Ok(Msg::TaskEnd(None))));
            run.reap(&sink).await;
            assert!(matches!(rx.try_recv(), Ok(Msg::Note { sev: Sev::Err, .. })));
        });
    }
}
