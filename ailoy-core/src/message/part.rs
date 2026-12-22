use std::fmt;

use serde::{Deserialize, Serialize};
use url::Url;

use crate::datatype::{Bytes, Value};

/// Represents a function call contained within a message part.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PartFunction {
    /// The name of the function
    pub name: String,

    /// The arguments of the function, usually represented as a JSON object.
    pub arguments: Value,
}

/// Image data in a [`Part`]: embedded bytes or a URL.
///
/// # Example
/// ```rust
/// # use ailoy_core::message::Part;
/// let part = Part::image_url("https://example.com/image.png".to_string()).unwrap();
/// assert!(part.is_image());
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum PartImage {
    Embedded { mime_type: String, data: Bytes },
    Url { url: String },
}

/// One content unit of a message (text, function call, value, image); a
/// `(text, image, text)` message is three parts. A part carries no intent such
/// as reasoning or tool call; that comes from its place in the
/// [`Message`](crate::message::Message).
///
/// # Example
///
/// ## Rust
/// ```rust
/// # use ailoy_core::message::Part;
/// let part = Part::text("Hello, world!");
/// assert!(part.is_text());
/// ```
///
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Part {
    /// Plain utf-8 encoded text.
    Text { text: String },

    /// A tool call requested by the model; `id` pairs it with its result.
    Function { id: String, function: PartFunction },

    /// Holds a structured data value, typically considered as a JSON structure.
    Value { value: Value },

    /// An image, embedded or by URL.
    Image { image: PartImage },
}

impl Part {
    pub fn text(v: impl Into<String>) -> Self {
        Self::Text { text: v.into() }
    }

    pub fn function(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<Value>,
    ) -> Self {
        Self::Function {
            id: id.into(),
            function: PartFunction {
                name: name.into(),
                arguments: arguments.into(),
            },
        }
    }

    pub fn image_embedded(mime_type: impl Into<String>, data: Bytes) -> anyhow::Result<Self> {
        Ok(Part::Image {
            image: PartImage::Embedded {
                mime_type: mime_type.into(),
                data,
            },
        })
    }

    pub fn image_url(url: String) -> anyhow::Result<Self> {
        let url = Url::parse(&url).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        Ok(Part::Image {
            image: PartImage::Url { url: url.into() },
        })
    }

    pub fn value(value: impl Into<Value>) -> Self {
        Part::Value {
            value: value.into(),
        }
    }

    pub fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    pub fn is_function(&self) -> bool {
        matches!(self, Self::Function { .. })
    }

    pub fn is_value(&self) -> bool {
        matches!(self, Self::Value { .. })
    }

    pub fn is_image(&self) -> bool {
        matches!(self, Self::Image { .. })
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text { text } => Some(text.as_str()),
            _ => None,
        }
    }

    pub fn as_text_mut(&mut self) -> Option<&mut String> {
        match self {
            Self::Text { text } => Some(text),
            _ => None,
        }
    }

    pub fn as_function(&self) -> Option<(&str, &str, &Value)> {
        match self {
            Self::Function {
                id,
                function: PartFunction { name, arguments },
            } => Some((id.as_str(), name.as_str(), arguments)),
            _ => None,
        }
    }

    pub fn as_function_mut(&mut self) -> Option<(&mut String, &mut String, &mut Value)> {
        match self {
            Self::Function {
                id,
                function: PartFunction { name, arguments },
            } => Some((id, name, arguments)),
            _ => None,
        }
    }

    pub fn as_value(&self) -> Option<&Value> {
        match self {
            Self::Value { value } => Some(value),
            _ => None,
        }
    }

    pub fn as_value_mut(&mut self) -> Option<&mut Value> {
        match self {
            Self::Value { value } => Some(value),
            _ => None,
        }
    }
}

impl fmt::Display for Part {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = serde_json::to_string(self).map_err(|_| fmt::Error)?;
        write!(f, "Part {}", s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datatype::{Bytes, Value};

    #[test]
    fn text_constructor_accessors_and_mutators() {
        let mut part = Part::text("hi");
        assert!(part.is_text());
        assert!(!part.is_function());
        assert!(!part.is_value());
        assert!(!part.is_image());
        assert_eq!(part.as_text(), Some("hi"));
        assert!(part.as_function().is_none());
        assert!(part.as_value().is_none());
        *part.as_text_mut().unwrap() = "bye".into();
        assert_eq!(part.as_text(), Some("bye"));
    }

    #[test]
    fn function_constructor_accessors_and_mutators() {
        let arguments = Value::object([("city", Value::string("Seoul"))]);
        let mut part = Part::function("call_1", "get_weather", arguments.clone());
        assert!(part.is_function());
        assert!(!part.is_text());
        let (id, name, args) = part.as_function().unwrap();
        assert_eq!(id, "call_1");
        assert_eq!(name, "get_weather");
        assert_eq!(args, &arguments);
        assert!(part.as_text().is_none());
        let (id, name, arguments) = part.as_function_mut().unwrap();
        *id = "call_2".into();
        *name = "get_time".into();
        *arguments = Value::object_empty();
        let (id, name, args) = part.as_function().unwrap();
        assert_eq!(id, "call_2");
        assert_eq!(name, "get_time");
        assert_eq!(args, &Value::object_empty());
    }

    #[test]
    fn value_constructor_accessors_and_mutators() {
        let value = Value::unsigned(42);
        let mut part = Part::value(value.clone());
        assert!(part.is_value());
        assert_eq!(part.as_value(), Some(&value));
        *part.as_value_mut().unwrap() = Value::string("changed");
        assert_eq!(part.as_value(), Some(&Value::string("changed")));
    }

    #[test]
    fn each_kind_answers_only_its_own_is_check() {
        let cases: [(&str, Part, bool, bool, bool, bool); 4] = [
            ("text", Part::text("hi"), true, false, false, false),
            (
                "function",
                Part::function("call_1", "get_weather", Value::object_empty()),
                false,
                true,
                false,
                false,
            ),
            (
                "value",
                Part::value(Value::null()),
                false,
                false,
                true,
                false,
            ),
            (
                "image_url",
                Part::image_url("https://example.com".into()).unwrap(),
                false,
                false,
                false,
                true,
            ),
        ];
        for (label, part, text, function, value, image) in cases {
            assert_eq!(part.is_text(), text, "{label}: is_text");
            assert_eq!(part.is_function(), function, "{label}: is_function");
            assert_eq!(part.is_value(), value, "{label}: is_value");
            assert_eq!(part.is_image(), image, "{label}: is_image");
        }
    }

    #[test]
    fn image_url_normalizes_and_rejects_invalid() {
        let part = Part::image_url("https://example.com".into()).unwrap();
        assert!(part.is_image());
        let Part::Image {
            image: PartImage::Url { url },
        } = part
        else {
            panic!("expected URL image part");
        };
        assert_eq!(url, "https://example.com/");
        assert!(Part::image_url("not a url".into()).is_err());
    }

    #[test]
    fn image_embedded_keeps_mime_type_and_bytes() {
        let bytes = Bytes::from(vec![0x89, 0x50, 0x4e, 0x47]);
        let part = Part::image_embedded("image/png", bytes.clone()).unwrap();
        assert!(part.is_image());
        let Part::Image {
            image: PartImage::Embedded { mime_type, data },
        } = part
        else {
            panic!("expected embedded image part");
        };
        assert_eq!(mime_type, "image/png");
        assert_eq!(data, bytes);
    }

    #[test]
    fn serde_round_trip_for_each_kind() {
        let text = Part::text("hi");
        assert_eq!(
            serde_json::to_string(&text).unwrap(),
            r#"{"type":"text","text":"hi"}"#
        );

        let samples = [
            Part::text("hi"),
            Part::function(
                "call_1",
                "get_weather",
                Value::object([("city", Value::string("Seoul"))]),
            ),
            Part::value(Value::bool(true)),
            Part::image_embedded("image/png", Bytes::from(vec![1, 2, 3])).unwrap(),
        ];
        for part in samples {
            let json = serde_json::to_string(&part).unwrap();
            let back: Part = serde_json::from_str(&json).unwrap();
            assert_eq!(part, back);
        }
    }

    #[test]
    fn display_formats_json() {
        let part = Part::text("hi");
        assert_eq!(part.to_string(), r#"Part {"type":"text","text":"hi"}"#);
    }
}
