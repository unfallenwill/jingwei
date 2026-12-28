use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    const ALL: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl std::str::FromStr for Effort {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|level| level.label() == s)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "invalid effort, choose {}",
                    Self::ALL.map(Self::label).join(", ")
                ))
            })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub default_model: String,
    default_effort: Option<Effort>,
    providers: BTreeMap<String, Provider>,
    #[serde(default = "turn_limit")]
    max_turns: u32,
}
fn turn_limit() -> u32 {
    100
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Provider {
    base_url: String,
    api_key: String,
    models: BTreeMap<String, Model>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    max_tokens: u32,
    context_size: u64,
    effort: Option<Effort>,
    #[serde(default)]
    thinking_level_map: BTreeMap<Effort, Option<String>>,
    thinking: Option<Value>,
    cache_control: Option<Value>,
}

impl Model {
    // Outer None hides a level. Inner None selects it without sending effort.
    fn wire_effort(&self, e: Effort) -> Option<Option<&str>> {
        if self.effort == Some(Effort::Off) {
            return (e == Effort::Off).then_some(None);
        }
        if let Some(mapped) = self.thinking_level_map.get(&e) {
            return mapped.as_deref().map(Some);
        }
        match e {
            Effort::Off => Some(None),
            Effort::Minimal => Some(Some("low")),
            Effort::XHigh | Effort::Max => None,
            _ => Some(Some(e.label())),
        }
    }
}

#[derive(Clone)]
pub struct ModelConfig {
    pub(crate) provider: String,
    pub(crate) model: String,
    pub(crate) base_url: String,
    pub(crate) api_key: String,
    pub(crate) max_tokens: u32,
    pub context_size: u64,
    pub(crate) effort: Option<Effort>,
    pub(crate) wire_effort: Option<String>,
    pub(crate) max_turns: u32,
    pub(crate) thinking: Option<Value>,
    pub(crate) cache_control: Option<Value>,
}
impl ModelConfig {
    pub fn name(&self) -> String {
        format!("{}/{}", self.provider, self.model)
    }
    pub fn effort(&self) -> Option<Effort> {
        self.effort
    }
    pub(crate) fn origin(&self) -> String {
        url::Url::parse(&self.base_url)
            .unwrap()
            .origin()
            .ascii_serialization()
    }
}

impl Settings {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| {
            Error::Msg(format!(
                "{}: {e}. See settings.example.json",
                path.display()
            ))
        })?;
        let cfg: Self = serde_json::from_str(&text).map_err(|e| {
            let message = e.to_string();
            let detail = if message.starts_with("missing field") {
                message
            } else if message.contains("expected one of `off`") {
                "invalid effort".into()
            } else {
                "check JSON, field names and types".into()
            };
            Error::Msg(format!(
                "{}: invalid settings at {}:{} ({detail}). See settings.example.json",
                path.display(),
                e.line(),
                e.column()
            ))
        })?;
        cfg.validate().map_err(|e| {
            Error::Msg(format!("{}: {}", path.display(), cfg.redact(e.to_string())))
        })?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.max_turns == 0 {
            return Err(Error::Msg("max_turns must be positive".into()));
        }
        let invalid_id =
            |s: &str| s.is_empty() || s.contains(|c: char| c.is_whitespace() || c.is_control());
        for (name, p) in &self.providers {
            let invalid = |field: &str| Error::Msg(format!("invalid providers.{name}.{field}"));
            if invalid_id(name) || name.contains('/') {
                return Err(Error::Msg("invalid provider name".into()));
            }
            if p.api_key.trim().is_empty() || p.api_key.contains(char::is_control) {
                return Err(invalid("api_key"));
            }
            let url = url::Url::parse(&p.base_url).map_err(|_| invalid("base_url"))?;
            if !matches!(url.scheme(), "https" | "http")
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
            {
                return Err(invalid("base_url"));
            }
            if p.models.is_empty() {
                return Err(invalid("models"));
            }
            for (id, m) in &p.models {
                if invalid_id(id) {
                    return Err(invalid("models key"));
                }
                let bad = |field: &str| invalid(&format!("models.{id}.{field}"));
                if m.thinking_level_map.values().flatten().any(|s| {
                    s.is_empty() || s.contains(|c: char| c.is_whitespace() || c.is_control())
                }) || (m.effort == Some(Effort::Off) && !m.thinking_level_map.is_empty())
                {
                    return Err(bad("thinking_level_map"));
                }
                if m.effort
                    .or(self.default_effort)
                    .is_some_and(|e| m.wire_effort(e).is_none())
                {
                    return Err(bad(
                        "effort (default unavailable, set model effort or enable level)",
                    ));
                }
                if m.max_tokens == 0 {
                    return Err(bad("max_tokens"));
                }
                if m.context_size == 0 {
                    return Err(bad("context_size"));
                }
                if m.thinking.as_ref().is_some_and(|v| !v.is_object()) {
                    return Err(bad("thinking"));
                }
                if m.cache_control.as_ref().is_some_and(|v| !v.is_object()) {
                    return Err(bad("cache_control"));
                }
            }
        }
        self.lookup(&self.default_model).map_err(|_| {
            Error::Msg("default_model must identify a configured provider/model".into())
        })?;
        Ok(())
    }

    fn lookup(&self, name: &str) -> Result<(&Provider, &Model)> {
        name.split_once('/')
            .and_then(|(provider, id)| {
                let p = self.providers.get(provider)?;
                Some((p, p.models.get(id)?))
            })
            .ok_or_else(|| {
                Error::Msg(self.redact(format!(
                    "unknown model {name:?}, expected provider/model in settings.json"
                )))
            })
    }
    pub fn models(&self) -> impl Iterator<Item = String> + '_ {
        self.providers
            .iter()
            .flat_map(|(name, p)| p.models.keys().map(move |id| format!("{name}/{id}")))
    }
    pub fn levels(&self, name: &str) -> Vec<&'static str> {
        let Ok((_, m)) = self.lookup(name) else {
            return vec![];
        };
        Effort::ALL
            .into_iter()
            .filter(|&e| m.wire_effort(e).is_some())
            .map(Effort::label)
            .collect()
    }
    pub fn resolve(&self, name: &str, requested: Option<Effort>) -> Result<ModelConfig> {
        let (_, m) = self.lookup(name)?;
        self.resolve_exact(name, requested.or(m.effort).or(self.default_effort))
    }
    pub fn resolve_exact(&self, name: &str, effort: Option<Effort>) -> Result<ModelConfig> {
        let (p, m) = self.lookup(name)?;
        let (provider, id) = name.split_once('/').unwrap();
        let wire_effort = match effort {
            None => None,
            Some(e) => m
                .wire_effort(e)
                .ok_or_else(|| {
                    Error::Msg(format!(
                        "effort {} unavailable, choose {}",
                        e.label(),
                        self.levels(name).join(", ")
                    ))
                })?
                .map(str::to_owned),
        };
        Ok(ModelConfig {
            provider: provider.into(),
            model: id.into(),
            base_url: p.base_url.clone(),
            api_key: p.api_key.clone(),
            max_tokens: m.max_tokens,
            context_size: m.context_size,
            effort,
            wire_effort,
            max_turns: self.max_turns,
            thinking: m.thinking.clone(),
            cache_control: m.cache_control.clone(),
        })
    }
    pub fn redactor(&self) -> Redactor {
        let mut keys: Vec<_> = self
            .providers
            .values()
            .map(|p| p.api_key.clone())
            .filter(|k| !k.is_empty())
            .collect();
        keys.sort_by_key(|k| std::cmp::Reverse(k.len()));
        Redactor(keys.into())
    }
    fn redact(&self, mut text: String) -> String {
        self.redactor().apply(&mut text);
        text
    }
}

// Logs and UI diagnostics share a filter without exposing the provider keys.
#[derive(Clone)]
pub struct Redactor(std::sync::Arc<[String]>);
impl Redactor {
    /// Match keys split across chunks before evicting old preview bytes.
    pub fn apply_to_tail(&self, text: &mut String, budget: usize) {
        self.apply(text);
        let keep = budget.saturating_add(self.0.first().map_or(0, String::len));
        if text.len() > keep.saturating_mul(2) {
            let cut = text.floor_char_boundary(text.len() - keep);
            text.drain(..cut);
        }
    }
    pub fn apply(&self, text: &mut String) {
        for key in self.0.iter() {
            if text.contains(key) {
                *text = text.replace(key, "[redacted]")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn load(cfg: &Value) -> Result<Settings> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        fs::write(&path, cfg.to_string()).unwrap();
        Settings::load(&path)
    }

    #[test]
    fn levels_resolve_per_model_and_provider() {
        let cfg=load(&json!({
            "default_model":"a/company/model","default_effort":"medium",
            "providers":{
                "a":{"api_key":"secret1","base_url":"https://example.com","models":{
                    "company/model":{"context_size":10,"max_tokens":5,"thinking_level_map":{"minimal":null,"low":null,"xhigh":"high","max":"ultra"}},
                    "other":{"context_size":10,"max_tokens":5,"effort":"off"}
                }},
                "b":{"api_key":"secret2","base_url":"https://example.org","models":{
                    "company/model":{"context_size":10,"max_tokens":5,"effort":"low"}
                }}
            }
        })).unwrap();
        let name = &cfg.default_model;
        assert_eq!(
            cfg.models().collect::<Vec<_>>(),
            ["a/company/model", "a/other", "b/company/model"]
        );
        assert_eq!(cfg.levels(name), ["off", "medium", "high", "xhigh", "max"]);
        assert_eq!(cfg.levels("a/other"), ["off"]);
        assert!(cfg.resolve(name, Some(Effort::Minimal)).is_err());
        assert!(cfg.resolve("a/other", Some(Effort::High)).is_err());
        assert_eq!(
            cfg.resolve(name, None).unwrap().wire_effort.as_deref(),
            Some("medium")
        );
        assert_eq!(
            cfg.resolve(name, Some(Effort::XHigh))
                .unwrap()
                .wire_effort
                .as_deref(),
            Some("high")
        );
        assert_eq!(cfg.resolve("a/other", None).unwrap().wire_effort, None);
        let b = cfg.resolve("b/company/model", None).unwrap();
        assert_eq!(b.api_key, "secret2");
        assert_eq!(b.model, "company/model");
        assert_eq!(b.effort, Some(Effort::Low));
        assert_eq!(
            cfg.redact("secret1 secret2".into()),
            "[redacted] [redacted]"
        );
        for label in Effort::ALL.map(Effort::label) {
            assert_eq!(label.parse::<Effort>().unwrap().label(), label)
        }
    }

    #[test]
    fn invalid_settings_are_rejected_without_echoing_credentials() {
        let base: Value = serde_json::from_str(include_str!("../settings.example.json")).unwrap();
        for (path, value) in [
            ("/default_model", json!("other/m")),
            ("/default_effort", json!("YOUR_API_KEY")),
            ("/max_turns", json!(0)),
            ("/providers/main/api_key", json!(" ")),
            (
                "/providers/main/base_url",
                json!("https://example.com/?key=YOUR_API_KEY"),
            ),
            ("/providers/main/models/YOUR_MODEL/max_tokens", json!(0)),
            ("/providers/main/models/YOUR_MODEL/context_size", json!(0)),
        ] {
            let mut v = base.clone();
            if path.matches('/').count() == 1 {
                v[&path[1..]] = value;
            } else {
                *v.pointer_mut(path).unwrap() = value;
            }
            let err = load(&v).err().unwrap().to_string();
            assert!(!err.contains("YOUR_API_KEY"), "{path}");
        }
        for map in [
            json!({"high":null}),
            json!({"medium":""}),
            json!({"invalid":"low"}),
            json!({"low":123}),
        ] {
            let mut v = base.clone();
            v["default_effort"] = json!("high");
            v["providers"]["main"]["models"]["YOUR_MODEL"]["thinking_level_map"] = map;
            assert!(load(&v).is_err())
        }
        let mut v = base;
        v["unknown"] = json!(true);
        assert!(load(&v).is_err());
        assert!(load(&json!({"default":"main","profiles":{}})).is_err());
    }
    #[test]
    fn split_secrets_are_masked_even_after_trimming_long_previews() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("settings.json");
        std::fs::write(&config, include_str!("../settings.example.json")).unwrap();
        let keys = Settings::load(&config).unwrap().redactor();
        let mut text = format!("{}YOUR_API_", "精卫".repeat(9000));
        keys.apply_to_tail(&mut text, 4096);
        assert!(text.len() < 5000);
        text.push_str("KEY");
        keys.apply_to_tail(&mut text, 4096);
        assert!(text.ends_with("[redacted]"));
    }
}
