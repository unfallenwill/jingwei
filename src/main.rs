mod app;
mod format;
mod ui;

use jingwei::{Error, Result};

fn main() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let result = rt.block_on(run());
    rt.shutdown_timeout(std::time::Duration::from_secs(1));
    if let Err((code, e)) = result {
        eprintln!("{}", ui::paint(&format!("jingwei: {e}"), ui::ERR_BG, true));
        std::process::exit(code);
    }
}

use app::{home, AppConfig, Args};
use clap::Parser;
use jingwei::{session, Settings};
use std::{
    io::{self, IsTerminal, Read},
    sync::Arc,
};
async fn run() -> std::result::Result<(), (i32, Error)> {
    let args = Args::parse();
    let invalid = |e| (2, e);
    let root = std::env::current_dir()
        .and_then(|p| p.canonicalize())
        .map_err(|e| (1, e.into()))?;
    if root.to_str().is_none() {
        return Err(invalid(Error::Msg("workspace path must be UTF-8".into())));
    }
    let home = home().ok_or_else(|| invalid(Error::Msg("cannot locate user home".into())))?;
    let dir = session::directory(&home, &root);
    if args.list {
        for id in session::list(&dir).map_err(|e| (1, e))? {
            println!("{id}")
        }
        return Ok(());
    }
    let id = if args.latest {
        Some(
            session::list(&dir)
                .map_err(|e| (1, e))?
                .into_iter()
                .next()
                .ok_or_else(|| invalid(Error::Msg("no sessions in this workspace".into())))?,
        )
    } else {
        args.resume
    };
    let settings = Settings::load(&home.join("settings.json")).map_err(invalid)?;
    let model = match &id {
        Some(id) => {
            let (name, level) = session::selection(&dir, id).map_err(invalid)?;
            if args.model.as_ref().is_some_and(|m| m != &name)
                || args.effort.is_some_and(|e| Some(e) != level)
            {
                return Err(invalid(Error::Msg(
                    "session model and effort are fixed, start a new session".into(),
                )));
            }
            settings.resolve_exact(&name, level)
        }
        None => settings.resolve(
            args.model.as_deref().unwrap_or(&settings.default_model),
            args.effort,
        ),
    }
    .map_err(invalid)?;
    let cfg = Arc::new(AppConfig {
        settings,
        root,
        directory: (!args.no_session).then_some(dir),
    });
    let task = if !args.task.is_empty() {
        Some(args.task.join(" "))
    } else if !io::stdin().is_terminal() {
        let mut text = String::new();
        io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| invalid(e.into()))?;
        Some(text)
    } else if !io::stdout().is_terminal() {
        return Err(invalid(Error::Msg("provide a task or pipe stdin".into())));
    } else {
        None
    };
    if task.as_ref().is_some_and(|t| t.trim().is_empty()) {
        return Err(invalid(Error::Msg("empty task".into())));
    }
    let session = cfg.open(&model, id.as_deref()).map_err(|e| (1, e))?;
    let result = match task {
        Some(text) => ui::plain::run(session, &text).await,
        None => ui::tui::run(cfg, session).await,
    };
    result.map_err(|e| {
        if matches!(e, Error::Interrupted) {
            (130, e)
        } else {
            (1, e)
        }
    })
}

#[cfg(test)]
mod test_util {
    pub struct EnvGuard {
        _guard: std::sync::MutexGuard<'static, ()>,
        original: Option<std::ffi::OsString>,
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            if let Some(v) = self.original.take() {
                std::env::set_var("NO_COLOR", v)
            } else {
                std::env::remove_var("NO_COLOR")
            }
        }
    }
    pub fn env_lock() -> EnvGuard {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let original = std::env::var_os("NO_COLOR");
        std::env::remove_var("NO_COLOR");
        EnvGuard {
            _guard: guard,
            original,
        }
    }
    pub fn block_on<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(f)
    }
}
