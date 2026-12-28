mod cli;
pub(crate) use cli::Args;
use jingwei::{session::Session, Agent, CancelToken, Effort, ModelConfig, Msg, Result, Settings};
use std::path::PathBuf;

pub struct AppConfig {
    pub settings: Settings,
    pub(crate) root: PathBuf,
    pub(crate) directory: Option<PathBuf>,
}
pub struct Conversation {
    agent: Agent,
    secrets: jingwei::Redactor,
    session: Option<Session>,
    pub warning: bool,
}
impl AppConfig {
    pub fn redact_history(&self, history: &mut [String]) {
        let keys = self.settings.redactor();
        for line in history {
            keys.apply(line)
        }
    }
    pub fn models(&self) -> impl Iterator<Item = String> + '_ {
        self.settings.models()
    }
    pub fn levels(&self, name: &str) -> Vec<&'static str> {
        self.settings.levels(name)
    }
    pub fn switch(
        &self,
        current: &mut Conversation,
        name: &str,
        level: Option<&str>,
    ) -> Result<bool> {
        if name == current.name() && level.is_none() {
            return Ok(false);
        }
        let requested = match level {
            None | Some("default") => None,
            Some(s) => Some(s.parse::<Effort>()?),
        };
        let model = self.settings.resolve(name, requested)?;
        if name == current.name() && model.effort() == current.agent.config().effort() {
            return Ok(false);
        }
        *current = self.open(&model, None)?;
        Ok(true)
    }
    pub fn open(&self, model: &ModelConfig, id: Option<&str>) -> Result<Conversation> {
        let mut agent = Agent::new(&self.root, model)?;
        let mut warning = false;
        let secrets = self.settings.redactor();
        let session = match (&self.directory, id) {
            (None, _) => None,
            (Some(dir), None) => Some(Session::create(
                dir,
                &self.root,
                secrets.clone(),
                model,
                &agent.prompt_id(),
            )?),
            (Some(dir), Some(id)) => {
                let (session, records, incomplete) = Session::resume(
                    dir,
                    id,
                    &self.root,
                    secrets.clone(),
                    model,
                    &agent.prompt_id(),
                )?;
                warning = agent.restore(&records)? || incomplete;
                Some(session)
            }
        };
        Ok(Conversation {
            agent,
            secrets,
            session,
            warning,
        })
    }
    pub fn persistent(&self) -> bool {
        self.directory.is_some()
    }
}
impl Conversation {
    pub fn name(&self) -> String {
        self.agent.config().name()
    }
    pub fn effort(&self) -> &'static str {
        self.agent
            .config()
            .effort()
            .map_or("default", Effort::label)
    }
    pub fn label(&self) -> String {
        format!("{} · {}", self.name(), self.effort())
    }
    pub fn context_size(&self) -> u64 {
        self.agent.config().context_size
    }
    pub fn banner(&self) -> String {
        let id = self
            .session
            .as_ref()
            .map(|s| s.id.as_str())
            .unwrap_or("in memory");
        let warning = if self.warning {
            " · interrupted session, verify any unfinished edits"
        } else {
            ""
        };
        let prompt = if self.session.as_ref().is_some_and(|s| s.prompt_changed) {
            " · instructions changed"
        } else {
            ""
        };
        format!("{} · session {id}{warning}{prompt}", self.label())
    }
    pub async fn run(
        &mut self,
        task: &str,
        mode: &str,
        token: &CancelToken,
        show: &(dyn Fn(Msg) + Send + Sync),
    ) -> Result<String> {
        let session = &mut self.session;
        let redact = |text: &mut String| self.secrets.apply(text);
        let display = |mut msg| {
            match &mut msg {
                Msg::Tool {
                    name,
                    summary,
                    output,
                } => {
                    redact(name);
                    redact(summary);
                    redact(output)
                }
                Msg::Note { text, .. } => redact(text),
                _ => (),
            }
            show(msg)
        };
        self.agent
            .run(task, mode, token, &display, &mut |event| {
                if let Some(s) = session {
                    s.append(event)?
                }
                Ok(())
            })
            .await
            .map_err(|mut e| {
                if let jingwei::Error::Msg(text) = &mut e {
                    redact(text)
                }
                e
            })
    }
}

pub fn home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .filter(|s| !s.is_empty())
        .map(|s| PathBuf::from(s).join(".jingwei"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_and_effort_switches_isolate_sessions_and_preserve_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("settings.json");
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../../settings.example.json")).unwrap();
        value["providers"]["other"] = value["providers"]["main"].clone();
        let original = value.to_string();
        std::fs::write(&path, &original).unwrap();
        let cfg = AppConfig {
            settings: Settings::load(&path).unwrap(),
            root: tmp.path().into(),
            directory: Some(tmp.path().join("sessions")),
        };
        let model = cfg
            .settings
            .resolve(&cfg.settings.default_model, None)
            .unwrap();
        let mut c = cfg.open(&model, None).unwrap();
        let id = |c: &Conversation| c.session.as_ref().unwrap().id.clone();
        let first = id(&c);
        let name = c.name();
        assert!(!cfg.switch(&mut c, &name, None).unwrap());
        assert!(!cfg.switch(&mut c, &name, Some("high")).unwrap());
        assert!(cfg.switch(&mut c, &name, Some("max")).is_err());
        assert_eq!(first, id(&c));
        assert!(cfg.switch(&mut c, &name, Some("low")).unwrap());
        let second = id(&c);
        assert_ne!(first, second);
        assert!(cfg.switch(&mut c, "unknown", None).is_err());
        assert_eq!(second, id(&c));
        assert!(cfg.switch(&mut c, "other/YOUR_MODEL", None).unwrap());
        assert_ne!(second, id(&c));
        assert_eq!(c.label(), "other/YOUR_MODEL · high");
        assert_eq!(std::fs::read_to_string(path).unwrap(), original);
    }
}
