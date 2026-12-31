use super::with_line_breaks_of;
use crate::{
    tool::{ToolDesc, ToolDescBuilder, ToolFunc},
    tool_func,
};

pub fn get_edit_tool_desc() -> ToolDesc {
    ToolDescBuilder::new("edit")
        .description(concat!(
            "Performs exact string replacements in a text file on the local filesystem. ",
            "When matching text from read tool output, preserve indentation exactly as it appears after the line number prefix; never include the line number prefix itself in old_string or new_string. ",
            "The edit fails if old_string is not unique in the file; provide more surrounding context to disambiguate, or pass replace_all=true to change every occurrence. ",
            "Use replace_all to rename a symbol across the file. ",
            "old_string must not be empty and must differ from new_string; use write to create or replace a whole file. ",
            "Binary or non-UTF-8 files return an error.",
        ))
        .parameters(crate::to_value!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to modify"
                },
                "old_string": {
                    "type": "string",
                    "description": "The text to replace"
                },
                "new_string": {
                    "type": "string",
                    "description": "The text to replace it with (must be different from old_string)"
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace all occurrences of old_string (default false)",
                    "default": false
                }
            },
            "required": ["path", "old_string", "new_string"]
        }))
        .build()
}

/// `content` with `old` replaced by `new`, and how many times it was, or the phase and
/// message of the error. In a file with CRLF line breaks, LF in `old` and `new` stands
/// for them, unless either has a CR of its own.
fn replace(
    content: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> Result<(String, usize), (&'static str, String)> {
    let (old, new) = if old.contains('\r') || new.contains('\r') {
        (old.into(), new.into())
    } else {
        (
            with_line_breaks_of(content, old),
            with_line_breaks_of(content, new),
        )
    };
    match content.matches(&*old).count() {
        0 => Err(("no_match", "old_string not found in file".to_string())),
        count if count > 1 && !replace_all => Err((
            "ambiguous_match",
            format!(
                "old_string is not unique ({count} occurrences); pass replace_all=true \
                 or provide more surrounding context"
            ),
        )),
        count => Ok((content.replace(&*old, &new), count)),
    }
}

pub fn get_edit_tool_func() -> ToolFunc {
    tool_func!(async |args: Value, sandbox: &Sandbox| -> Value {
        let Some(path) = args.pointer("/path").and_then(|v| v.as_str()) else {
            return crate::to_value!({
                "error": "missing required parameter: path",
                "phase": "validation",
            });
        };
        let Some(old) = args.pointer("/old_string").and_then(|v| v.as_str()) else {
            return crate::to_value!({
                "error": "missing required parameter: old_string",
                "phase": "validation",
            });
        };
        let Some(new) = args.pointer("/new_string").and_then(|v| v.as_str()) else {
            return crate::to_value!({
                "error": "missing required parameter: new_string",
                "phase": "validation",
            });
        };
        if old.is_empty() {
            return crate::to_value!({
                "error": "old_string must not be empty; use write to create or replace a whole file",
                "phase": "validation",
            });
        }
        if old == new {
            return crate::to_value!({
                "error": "old_string and new_string must differ",
                "phase": "validation",
            });
        }
        let replace_all = args
            .pointer("/replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let bytes = match crate::console::read(sandbox, path).await {
            Ok(bytes) => bytes,
            Err(e) => {
                return crate::to_value!({
                    "error": format!("read {path}: {e}"),
                    "phase": "io",
                });
            }
        };
        let original = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                return crate::to_value!({
                    "error": format!("file {path} is not valid UTF-8"),
                    "phase": "validation",
                });
            }
        };

        let (updated, replacements) = match replace(&original, old, new, replace_all) {
            Ok(replaced) => replaced,
            Err((phase, error)) => {
                return crate::to_value!({
                    "error": error,
                    "phase": phase,
                });
            }
        };

        // No `mkdir`: the file was just read, so its parent exists.
        match crate::console::write(sandbox, path, updated).await {
            Ok(_) => crate::to_value!({
                "ok": true,
                "replacements": replacements as i64,
            }),
            Err(e) => crate::to_value!({
                "error": format!("write {path}: {e}"),
                "phase": "io",
            }),
        }
    })
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;

    use super::*;
    use crate::{console::Sandbox, datatype::Value, message::Message, test_sandbox, to_value};

    /// Where a test puts the file a call works on.
    const PATH: &str = "/tmp/subject";

    async fn call(sandbox: &Sandbox, args: Value) -> Message {
        let f = get_edit_tool_func();
        f.call(args, "1", crate::tool::ToolEnv::new(Some(sandbox), None))
            .next()
            .await
            .unwrap()
            .message
    }

    #[test]
    fn test_edit_keeps_crlf_line_breaks() {
        let crlf = "a\r\nb\r\nc\r\n";
        for (old, new, expected) in [
            ("a\nb", "a\nB", "a\r\nB\r\nc\r\n"),
            ("b", "b\nx", "a\r\nb\r\nx\r\nc\r\n"),
            // A CR in either one says which line breaks are meant.
            ("a\r\nb", "a\nb", "a\nb\r\nc\r\n"),
        ] {
            assert_eq!(
                replace(crlf, old, new, false),
                Ok((expected.to_string(), 1)),
                "{old:?}"
            );
        }
        assert_eq!(replace("a\nb\n", "a\nb", "c", false), Ok(("c\n".into(), 1)));
    }

    #[tokio::test]
    async fn test_edit_unique_replacement() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "hello world\n")
            .await
            .unwrap();
        let msg = call(
            &sandbox,
            to_value!({
                "path": PATH,
                "old_string": "world",
                "new_string": "ailoy",
            }),
        )
        .await;
        assert!(
            msg.contents[0]
                .as_value()
                .unwrap()
                .pointer("/ok")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        );
        assert_eq!(
            String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap()).unwrap(),
            "hello ailoy\n"
        );
    }

    #[tokio::test]
    async fn test_edit_ambiguous_match_fails() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "x\nx\n")
            .await
            .unwrap();
        let msg = call(
            &sandbox,
            to_value!({
                "path": PATH,
                "old_string": "x",
                "new_string": "y",
            }),
        )
        .await;
        let phase = msg.contents[0]
            .as_value()
            .unwrap()
            .pointer("/phase")
            .and_then(|v| v.as_str())
            .unwrap();
        assert_eq!(phase, "ambiguous_match");
        assert_eq!(
            String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap()).unwrap(),
            "x\nx\n"
        );
    }

    #[tokio::test]
    async fn test_edit_replace_all() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "x\nx\nx\n")
            .await
            .unwrap();
        let msg = call(
            &sandbox,
            to_value!({
                "path": PATH,
                "old_string": "x",
                "new_string": "y",
                "replace_all": true,
            }),
        )
        .await;
        let n = msg.contents[0]
            .as_value()
            .unwrap()
            .pointer("/replacements")
            .and_then(|v| v.as_integer())
            .unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap()).unwrap(),
            "y\ny\ny\n"
        );
    }

    #[tokio::test]
    async fn test_edit_no_match() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "abc").await.unwrap();
        let msg = call(
            &sandbox,
            to_value!({
                "path": PATH,
                "old_string": "zzz",
                "new_string": "yyy",
            }),
        )
        .await;
        let phase = msg.contents[0]
            .as_value()
            .unwrap()
            .pointer("/phase")
            .and_then(|v| v.as_str())
            .unwrap();
        assert_eq!(phase, "no_match");
    }

    #[tokio::test]
    async fn test_edit_empty_old_string_rejected() {
        let sandbox = test_sandbox().await;
        // An empty `old_string` matches four times in "abc" and once in an empty file.
        for (content, replace_all) in [("abc", true), ("abc", false), ("", false)] {
            crate::console::write(&sandbox, PATH, content)
                .await
                .unwrap();
            let msg = call(
                &sandbox,
                to_value!({
                    "path": PATH,
                    "old_string": "",
                    "new_string": "X",
                    "replace_all": replace_all,
                }),
            )
            .await;
            let result = msg.contents[0].as_value().unwrap();
            let case = format!("{content:?}, replace_all {replace_all}");
            assert_eq!(
                result.pointer("/phase").and_then(|v| v.as_str()),
                Some("validation"),
                "{case}"
            );
            let error = result.pointer("/error").and_then(|v| v.as_str()).unwrap();
            assert!(error.contains("use write"), "{case}: {error}");
            assert_eq!(
                crate::console::read(&sandbox, PATH).await.unwrap(),
                content.as_bytes(),
                "{case}"
            );
        }
        // The check comes before the read, so a file that does not exist yet gets the
        // same answer.
        let msg = call(
            &sandbox,
            to_value!({ "path": "/tmp/missing", "old_string": "", "new_string": "X" }),
        )
        .await;
        assert_eq!(
            msg.contents[0]
                .as_value()
                .unwrap()
                .pointer("/phase")
                .and_then(|v| v.as_str()),
            Some("validation")
        );
    }

    #[tokio::test]
    async fn test_edit_old_equals_new_rejected() {
        let sandbox = test_sandbox().await;
        let msg = call(
            &sandbox,
            to_value!({
                "path": "/tmp/anything",
                "old_string": "same",
                "new_string": "same",
            }),
        )
        .await;
        let phase = msg.contents[0]
            .as_value()
            .unwrap()
            .pointer("/phase")
            .and_then(|v| v.as_str())
            .unwrap();
        assert_eq!(phase, "validation");
    }

    #[tokio::test]
    async fn test_edit_missing_parameter_validation_errors() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "abc").await.unwrap();
        for (missing, args) in [
            ("path", to_value!({ "old_string": "a", "new_string": "b" })),
            ("old_string", to_value!({ "path": PATH, "new_string": "b" })),
            ("new_string", to_value!({ "path": PATH, "old_string": "a" })),
        ] {
            let msg = call(&sandbox, args).await;
            let result = msg.contents[0].as_value().unwrap();
            assert_eq!(
                result.pointer("/phase").and_then(|v| v.as_str()),
                Some("validation"),
                "{missing}"
            );
            assert_eq!(
                result.pointer("/error").and_then(|v| v.as_str()),
                Some(format!("missing required parameter: {missing}").as_str())
            );
        }
        assert_eq!(crate::console::read(&sandbox, PATH).await.unwrap(), b"abc");
    }

    #[tokio::test]
    async fn test_edit_non_utf8_file_validation_error() {
        let sandbox = test_sandbox().await;
        let bytes = vec![0xff, 0xfe, 0xfd];
        crate::console::write(&sandbox, PATH, &bytes).await.unwrap();
        let msg = call(
            &sandbox,
            to_value!({
                "path": PATH,
                "old_string": "a",
                "new_string": "b",
            }),
        )
        .await;
        let result = msg.contents[0].as_value().unwrap();
        assert_eq!(
            result.pointer("/phase").and_then(|v| v.as_str()),
            Some("validation")
        );
        let error = result.pointer("/error").and_then(|v| v.as_str()).unwrap();
        assert!(error.contains("not valid UTF-8"), "{error}");
        assert_eq!(crate::console::read(&sandbox, PATH).await.unwrap(), bytes);
    }

    #[tokio::test]
    async fn test_edit_missing_file_io_error() {
        let sandbox = test_sandbox().await;
        let msg = call(
            &sandbox,
            to_value!({
                "path": "/tmp/missing",
                "old_string": "a",
                "new_string": "b",
            }),
        )
        .await;
        let result = msg.contents[0].as_value().unwrap();
        assert_eq!(
            result.pointer("/phase").and_then(|v| v.as_str()),
            Some("io")
        );
    }
}
