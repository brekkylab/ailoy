mod bing;
mod brave;
mod duckduckgo;
mod google;
mod mojeek;
mod naver;
mod startpage;
mod yahoo;
mod yandex;

pub use bing::Bing;
pub use brave::Brave;
pub use duckduckgo::DuckDuckGo;
pub use google::Google;
pub use mojeek::Mojeek;
pub use naver::Naver;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
pub use startpage::Startpage;
pub use yahoo::Yahoo;
pub use yandex::Yandex;

use super::engine::SearchEngine;

/// A web search engine the `web_search` tool can query.
///
/// Pass a subset to [`AgentSpec::web_search_tool`](crate::agent::AgentSpec::web_search_tool)
/// to restrict which engines are used. An empty list falls back to all engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum WebSearchEngineKind {
    Bing,
    Brave,
    DuckDuckGo,
    Google,
    Mojeek,
    Naver,
    Startpage,
    Yahoo,
    Yandex,
}

impl WebSearchEngineKind {
    pub const ALL: &'static [WebSearchEngineKind] = &[
        WebSearchEngineKind::Bing,
        WebSearchEngineKind::Brave,
        WebSearchEngineKind::DuckDuckGo,
        WebSearchEngineKind::Google,
        WebSearchEngineKind::Mojeek,
        WebSearchEngineKind::Naver,
        WebSearchEngineKind::Startpage,
        WebSearchEngineKind::Yahoo,
        WebSearchEngineKind::Yandex,
    ];

    /// Returns the engine's canonical name string, matching `SearchEngine::name()`.
    pub fn name(&self) -> &'static str {
        match self {
            WebSearchEngineKind::Bing => "Bing",
            WebSearchEngineKind::Brave => "Brave",
            WebSearchEngineKind::DuckDuckGo => "DuckDuckGo",
            WebSearchEngineKind::Google => "Google",
            WebSearchEngineKind::Mojeek => "Mojeek",
            WebSearchEngineKind::Naver => "Naver",
            WebSearchEngineKind::Startpage => "Startpage",
            WebSearchEngineKind::Yahoo => "Yahoo",
            WebSearchEngineKind::Yandex => "Yandex",
        }
    }

    /// Constructs a boxed `SearchEngine` for this kind.
    pub fn instantiate(&self) -> Box<dyn SearchEngine> {
        match self {
            WebSearchEngineKind::Bing => Box::new(Bing::new().expect("Bing init failed")),
            WebSearchEngineKind::Brave => Box::new(Brave::new().expect("Brave init failed")),
            WebSearchEngineKind::DuckDuckGo => {
                Box::new(DuckDuckGo::new().expect("DuckDuckGo init failed"))
            }
            WebSearchEngineKind::Google => Box::new(Google::new().expect("Google init failed")),
            WebSearchEngineKind::Mojeek => Box::new(Mojeek::new().expect("Mojeek init failed")),
            WebSearchEngineKind::Naver => Box::new(Naver::new().expect("Naver init failed")),
            WebSearchEngineKind::Startpage => {
                Box::new(Startpage::new().expect("Startpage init failed"))
            }
            WebSearchEngineKind::Yahoo => Box::new(Yahoo::new().expect("Yahoo init failed")),
            WebSearchEngineKind::Yandex => Box::new(Yandex::new().expect("Yandex init failed")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::WebSearchEngineKind as Kind;

    const ENGINES: [(Kind, &str); 9] = [
        (Kind::Bing, "Bing"),
        (Kind::Brave, "Brave"),
        (Kind::DuckDuckGo, "DuckDuckGo"),
        (Kind::Google, "Google"),
        (Kind::Mojeek, "Mojeek"),
        (Kind::Naver, "Naver"),
        (Kind::Startpage, "Startpage"),
        (Kind::Yahoo, "Yahoo"),
        (Kind::Yandex, "Yandex"),
    ];

    #[test]
    fn all_contains_each_engine_once() {
        assert_eq!(Kind::ALL.len(), ENGINES.len());
        for (kind, _) in ENGINES {
            assert!(Kind::ALL.contains(&kind), "missing {kind:?}");
        }
    }

    /// The JSON schema lists the enum's variants in order, including one that `ALL` leaves out.
    #[test]
    fn all_holds_every_variant() {
        let schema = serde_json::to_value(schemars::schema_for!(Kind)).unwrap();
        let names: Vec<_> = Kind::ALL.iter().map(Kind::name).collect();
        assert_eq!(schema["enum"], serde_json::json!(names));
    }

    #[test]
    fn canonical_names_are_unique() {
        let mut names = HashSet::new();
        for (kind, name) in ENGINES {
            assert_eq!(kind.name(), name, "{kind:?}");
            assert!(names.insert(kind.name()), "duplicate name {name}");
        }
    }

    #[test]
    fn json_round_trip_uses_canonical_names() {
        for (kind, name) in ENGINES {
            let json = serde_json::to_value(kind).unwrap();
            assert_eq!(json, name, "{kind:?}");
            assert_eq!(serde_json::from_value::<Kind>(json).unwrap(), kind);
        }
    }

    #[test]
    fn unknown_engine_is_rejected() {
        assert!(serde_json::from_str::<Kind>(r#""Ask""#).is_err());
    }
}
