use super::with_line_breaks_of;
use crate::{
    console::Sandbox,
    datatype::Value,
    tool::{ToolDesc, ToolDescBuilder, ToolFunc},
    tool_func,
};

#[derive(Debug)]
enum PatchOp {
    Add {
        path: String,
        content: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<Hunk>,
    },
    Delete {
        path: String,
    },
}

#[derive(Debug, Default)]
struct Hunk {
    /// The `@@ <header>` lines before the hunk, in order: each is looked for after
    /// the one before it, and the hunk is matched after the last.
    anchors: Vec<String>,
    /// The context and removed lines; `None` if there are none, unlike one blank line.
    before: Option<String>,
    /// The context and added lines; `None` if there are none, unlike one blank line.
    after: Option<String>,
    /// `*** End of File`: the hunk is at the end of the file.
    at_eof: bool,
}

/// Parse the patch language of Codex's `apply_patch` (see the tool description).
fn parse_patch(text: &str) -> anyhow::Result<Vec<PatchOp>> {
    let trimmed = text.trim_matches('\n');
    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.first().map(|s| s.trim_end()) != Some("*** Begin Patch") {
        anyhow::bail!("patch must start with '*** Begin Patch'");
    }
    if lines.last().map(|s| s.trim_end()) != Some("*** End Patch") {
        anyhow::bail!("patch must end with '*** End Patch'");
    }
    let body = &lines[1..lines.len() - 1];
    // A file operation's header, which ends the lines of the one before it.
    let is_header = |l: &str| l.starts_with("*** ") && l.trim_end() != "*** End of File";

    let mut ops = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let line = body[i];
        if let Some(path) = line.strip_prefix("*** Add File: ") {
            i += 1;
            let mut content_lines: Vec<&str> = Vec::new();
            while i < body.len() && !is_header(body[i]) {
                let l = body[i];
                let stripped = l.strip_prefix('+').unwrap_or(l);
                content_lines.push(stripped);
                i += 1;
            }
            let mut content = content_lines.join("\n");
            if !content.is_empty() {
                content.push('\n');
            }
            ops.push(PatchOp::Add {
                path: path.trim().to_string(),
                content,
            });
        } else if let Some(path) = line.strip_prefix("*** Delete File: ") {
            i += 1;
            ops.push(PatchOp::Delete {
                path: path.trim().to_string(),
            });
        } else if let Some(path) = line.strip_prefix("*** Update File: ") {
            i += 1;
            let move_to = match body.get(i).and_then(|l| l.strip_prefix("*** Move to: ")) {
                Some(to) => {
                    i += 1;
                    Some(to.trim().to_string())
                }
                None => None,
            };
            let mut hunks: Vec<Hunk> = Vec::new();
            while i < body.len() && !is_header(body[i]) {
                let mut hunk = Hunk::default();
                while let Some(anchor) = body.get(i).and_then(|l| l.strip_prefix("@@")) {
                    let anchor = anchor.trim();
                    if !anchor.is_empty() {
                        hunk.anchors.push(anchor.to_string());
                    }
                    i += 1;
                }
                let mut before_lines: Vec<&str> = Vec::new();
                let mut after_lines: Vec<&str> = Vec::new();
                while i < body.len() && !body[i].starts_with("@@") && !is_header(body[i]) {
                    let l = body[i];
                    i += 1;
                    // Empty lines before the next hunk or header separate the two.
                    let next = body[i..].iter().find(|l| !l.is_empty());
                    if l.is_empty() && next.is_none_or(|l| l.starts_with("@@") || is_header(l)) {
                        continue;
                    }
                    if l.trim_end() == "*** End of File" {
                        hunk.at_eof = true;
                        break;
                    } else if let Some(rest) = l.strip_prefix('+') {
                        after_lines.push(rest);
                    } else if let Some(rest) = l.strip_prefix('-') {
                        before_lines.push(rest);
                    } else if let Some(rest) = l.strip_prefix(' ') {
                        before_lines.push(rest);
                        after_lines.push(rest);
                    } else if l.is_empty() {
                        before_lines.push("");
                        after_lines.push("");
                    } else {
                        anyhow::bail!("unrecognized hunk line: {l:?}");
                    }
                }
                if before_lines.is_empty() && after_lines.is_empty() {
                    anyhow::bail!("empty hunk for {path}");
                }
                hunk.before = (!before_lines.is_empty()).then(|| before_lines.join("\n"));
                hunk.after = (!after_lines.is_empty()).then(|| after_lines.join("\n"));
                hunks.push(hunk);
            }
            ops.push(PatchOp::Update {
                path: path.trim().to_string(),
                move_to,
                hunks,
            });
        } else {
            anyhow::bail!("unexpected line in patch: {line:?}");
        }
    }
    Ok(ops)
}

/// Where `before` is whole lines of `content`, looking from the line start `from`:
/// the start of its first line, and the range of the text itself. The first line's
/// indentation and the last line's trailing whitespace may be missing from `before`.
fn find_lines(content: &str, from: usize, before: &str) -> Vec<(usize, std::ops::Range<usize>)> {
    let indent = |s: &str| s.len() - s.trim_start_matches([' ', '\t']).len();
    let mut found = Vec::new();
    let mut line_start = from;
    for line in content[from..].split_inclusive('\n') {
        let at = line_start + indent(line).saturating_sub(indent(before));
        if let Some(rest) = content[at..].strip_prefix(before)
            && rest.lines().next().unwrap_or("").trim().is_empty()
        {
            found.push((line_start, at..at + before.len()));
        }
        line_start += line.len();
    }
    found
}

/// `content` with `hunks` applied in order, each matched exactly once after its
/// anchors, on whole lines. A hunk with no context or removed lines inserts its
/// lines after the last anchor's line, or at the end of the file without one.
/// In a file with CRLF line breaks, the hunks' lines match and are written with them.
fn apply_hunks(path: &str, mut content: String, hunks: &[Hunk]) -> anyhow::Result<String> {
    let line_break = with_line_breaks_of(&content, "\n");
    let in_file = |text: &str| text.replace('\n', &line_break);
    for (i, hunk) in hunks.iter().enumerate() {
        let n = i + 1;
        let after = hunk.after.as_deref().map(in_file);
        let mut from = 0;
        for anchor in &hunk.anchors {
            let Some(at) = content[from..].find(anchor.as_str()) else {
                anyhow::bail!("hunk #{n}: anchor {anchor:?} not found in {path}");
            };
            let line_end = content[from + at..]
                .find('\n')
                .map_or(content.len(), |e| from + at + e + 1);
            from = line_end;
        }

        let Some(before) = &hunk.before else {
            let at = if hunk.anchors.is_empty() || hunk.at_eof {
                content.len()
            } else {
                from
            };
            let newline = if at > 0 && !content[..at].ends_with('\n') {
                &*line_break
            } else {
                ""
            };
            let after = after.unwrap_or_default();
            content.insert_str(at, &format!("{newline}{after}{line_break}"));
            continue;
        };

        let mut found = find_lines(&content, from, &in_file(before));
        if hunk.at_eof {
            found.retain(|(_, text)| content[text.end..].trim().is_empty());
            if found.is_empty() {
                anyhow::bail!("hunk #{n} not found at the end of {path}; expected:\n{before}");
            }
        } else if found.len() > 1 {
            anyhow::bail!(
                "hunk #{n} matches {} locations in {path}; need more context or an @@ anchor",
                found.len()
            );
        }
        let Some((line_start, text)) = found.pop() else {
            anyhow::bail!("hunk #{n} not found in {path}; expected:\n{before}");
        };
        match after {
            Some(after) => content.replace_range(text, &after),
            // Nothing is left of the lines, so the last one's line break goes too.
            None => {
                let end = content[text.end..]
                    .find('\n')
                    .map_or(content.len(), |e| text.end + e + 1);
                content.replace_range(line_start..end, "");
            }
        }
    }
    Ok(content)
}

/// Write `bytes` to `path`, making its directories if they are not there yet.
async fn write_creating_dirs(sandbox: &Sandbox, path: &str, bytes: Vec<u8>) -> anyhow::Result<()> {
    crate::console::write(sandbox, path, bytes).await?;
    Ok(())
}

async fn remove(sandbox: &Sandbox, path: &str) -> anyhow::Result<()> {
    let result = crate::console::exec(sandbox, ["rm", "-f", path], None).await?;
    if result.code != 0 {
        anyhow::bail!("rm {path}: {}", result.stderr.trim());
    }
    Ok(())
}

async fn apply_op(op: &PatchOp, sandbox: &Sandbox) -> anyhow::Result<String> {
    match op {
        // `Add` and a move may name a path whose directories are not there yet.
        PatchOp::Add { path, content } => {
            write_creating_dirs(sandbox, path, content.as_bytes().to_vec()).await?;
            Ok(format!("added {path}"))
        }
        PatchOp::Delete { path } => {
            remove(sandbox, path).await?;
            Ok(format!("deleted {path}"))
        }
        PatchOp::Update {
            path,
            move_to,
            hunks,
        } => {
            let content = String::from_utf8(crate::console::read(sandbox, path).await?)
                .map_err(|_| anyhow::anyhow!("file {path} is not valid UTF-8"))?;
            let content = apply_hunks(path, content, hunks)?;
            match move_to {
                Some(to) => {
                    write_creating_dirs(sandbox, to, content.into_bytes()).await?;
                    remove(sandbox, path).await?;
                    Ok(format!("updated {path}, moved to {to}"))
                }
                None => {
                    crate::console::write(sandbox, path, content).await?;
                    Ok(format!("updated {path}"))
                }
            }
        }
    }
}

/// `apply_patch` after Codex's function (JSON) variant, the one it gives models
/// without freeform tools; the description is Codex's.
pub fn get_apply_patch_tool_desc() -> ToolDesc {
    ToolDescBuilder::new("apply_patch")
        .description(r#"Use the `apply_patch` tool to edit files.
Your patch language is a stripped-down, file-oriented diff format designed to be easy to parse and safe to apply. You can think of it as a high-level envelope:

*** Begin Patch
[ one or more file sections ]
*** End Patch

Within that envelope, you get a sequence of file operations.
You MUST include a header to specify the action you are taking.
Each operation starts with one of three headers:

*** Add File: <path> - create a new file. Every following line is a + line (the initial contents).
*** Delete File: <path> - remove an existing file. Nothing follows.
*** Update File: <path> - patch an existing file in place (optionally with a rename).

May be immediately followed by *** Move to: <new path> if you want to rename the file.
Then one or more “hunks”, each introduced by @@ (optionally followed by a hunk header).
Within a hunk each line starts with:

For instructions on [context_before] and [context_after]:
- By default, show 3 lines of code immediately above and 3 lines immediately below each change. If a change is within 3 lines of a previous change, do NOT duplicate the first change’s [context_after] lines in the second change’s [context_before] lines.
- If 3 lines of context is insufficient to uniquely identify the snippet of code within the file, use the @@ operator to indicate the class or function to which the snippet belongs. For instance, we might have:
@@ class BaseClass
[3 lines of pre-context]
- [old_code]
+ [new_code]
[3 lines of post-context]

- If a code block is repeated so many times in a class or function such that even a single `@@` statement and 3 lines of context cannot uniquely identify the snippet of code, you can use multiple `@@` statements to jump to the right context. For instance:

@@ class BaseClass
@@ 	 def method():
[3 lines of pre-context]
- [old_code]
+ [new_code]
[3 lines of post-context]

The full grammar definition is below:
Patch := Begin { FileOp } End
Begin := "*** Begin Patch" NEWLINE
End := "*** End Patch" NEWLINE
FileOp := AddFile | DeleteFile | UpdateFile
AddFile := "*** Add File: " path NEWLINE { "+" line NEWLINE }
DeleteFile := "*** Delete File: " path NEWLINE
UpdateFile := "*** Update File: " path NEWLINE [ MoveTo ] { Hunk }
MoveTo := "*** Move to: " newPath NEWLINE
Hunk := "@@" [ header ] NEWLINE { HunkLine } [ "*** End of File" NEWLINE ]
HunkLine := (" " | "-" | "+") text NEWLINE

A full patch can combine several operations:

*** Begin Patch
*** Add File: hello.txt
+Hello world
*** Update File: src/app.py
*** Move to: src/main.py
@@ def greet():
-print("Hi")
+print("Hello, world!")
*** Delete File: obsolete.txt
*** End Patch

It is important to remember:

- You must include a header with your intended action (Add/Delete/Update)
- You must prefix new lines with `+` even when creating a new file
"#)
        .parameters(crate::to_value!({
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "The entire contents of the apply_patch command"
                }
            },
            "required": ["input"],
            "additionalProperties": false
        }))
        .build()
}

pub fn get_apply_patch_tool_func() -> ToolFunc {
    tool_func!(async |args: Value, sandbox: &Sandbox| -> Value {
        let Some(patch_text) = args.pointer("/input").and_then(|v| v.as_str()) else {
            return crate::to_value!({
                "error": "missing required parameter: input",
                "phase": "validation",
            });
        };

        let ops = match parse_patch(patch_text) {
            Ok(o) => o,
            Err(e) => {
                return crate::to_value!({
                    "error": format!("parse: {e}"),
                    "phase": "parse",
                });
            }
        };

        let mut summary: Vec<Value> = Vec::new();
        for op in &ops {
            match apply_op(op, sandbox).await {
                Ok(msg) => summary.push(Value::from(msg)),
                Err(e) => {
                    return crate::to_value!({
                        "error": format!("{e}"),
                        "applied": Value::Array(summary),
                        "phase": "apply",
                    });
                }
            }
        }
        crate::to_value!({
            "ok": true,
            "applied": Value::Array(summary),
        })
    })
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;

    use super::*;
    use crate::{console::Sandbox, message::Message, test_sandbox, to_value};

    /// Where a test puts the file a call works on.
    const PATH: &str = "/tmp/subject";

    async fn call(sandbox: &Sandbox, args: Value) -> Message {
        let f = get_apply_patch_tool_func();
        f.call(args, "1", crate::tool::ToolEnv::new(Some(sandbox), None))
            .next()
            .await
            .unwrap()
            .message
    }

    #[tokio::test]
    async fn test_apply_patch_add_file() {
        // In directories that are not there yet, which the tool makes.
        let path = "/tmp/new/dir/new.txt";
        let patch = format!("*** Begin Patch\n*** Add File: {path}\n+hello\n+world\n*** End Patch");
        let sandbox = test_sandbox().await;
        let msg = call(&sandbox, to_value!({ "input": patch })).await;
        assert!(
            msg.contents[0]
                .as_value()
                .unwrap()
                .pointer("/ok")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            "result: {:?}",
            msg.contents[0]
        );
        assert_eq!(
            crate::console::read(&sandbox, path).await.unwrap(),
            b"hello\nworld\n"
        );
    }

    #[tokio::test]
    async fn test_apply_patch_update_file() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "alpha\nbeta\ngamma\n")
            .await
            .unwrap();
        let patch = format!(
            "*** Begin Patch\n*** Update File: {}\n@@\n alpha\n-beta\n+BETA\n gamma\n*** End Patch",
            PATH
        );
        let msg = call(&sandbox, to_value!({ "input": patch })).await;
        assert!(
            msg.contents[0]
                .as_value()
                .unwrap()
                .pointer("/ok")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            "result: {:?}",
            msg.contents[0]
        );
        assert_eq!(
            String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap()).unwrap(),
            "alpha\nBETA\ngamma\n"
        );
    }

    #[tokio::test]
    async fn test_apply_patch_delete_file() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "doomed")
            .await
            .unwrap();
        let patch = format!("*** Begin Patch\n*** Delete File: {PATH}\n*** End Patch");
        let msg = call(&sandbox, to_value!({ "input": patch })).await;
        assert!(
            msg.contents[0]
                .as_value()
                .unwrap()
                .pointer("/ok")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        );
        let gone = crate::console::read(&sandbox, PATH).await.unwrap_err();
        assert_eq!(gone.status(), Some(404), "{gone}");
    }

    #[tokio::test]
    async fn test_apply_patch_missing_envelope() {
        let sandbox = test_sandbox().await;
        let msg = call(&sandbox, to_value!({ "input": "*** Add File: foo\n+x" })).await;
        let phase = msg.contents[0]
            .as_value()
            .unwrap()
            .pointer("/phase")
            .and_then(|v| v.as_str())
            .unwrap();
        assert_eq!(phase, "parse");
    }

    #[tokio::test]
    async fn test_apply_patch_hunk_not_found() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "alpha\nbeta\n")
            .await
            .unwrap();
        let patch = format!(
            "*** Begin Patch\n*** Update File: {}\n@@\n nonexistent\n-beta\n+BETA\n*** End Patch",
            PATH
        );
        let msg = call(&sandbox, to_value!({ "input": patch })).await;
        let phase = msg.contents[0]
            .as_value()
            .unwrap()
            .pointer("/phase")
            .and_then(|v| v.as_str())
            .unwrap();
        assert_eq!(phase, "apply");
        assert_eq!(
            String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap()).unwrap(),
            "alpha\nbeta\n",
            "file must be unchanged when hunk fails"
        );
    }

    #[tokio::test]
    async fn test_apply_patch_multi_hunk_in_one_file() {
        let sandbox = test_sandbox().await;
        crate::console::write(&sandbox, PATH, "a\nb\nc\nd\ne\n")
            .await
            .unwrap();
        let patch = format!(
            "*** Begin Patch\n*** Update File: {}\n@@\n-a\n+A\n@@\n-d\n+D\n*** End Patch",
            PATH
        );
        let msg = call(&sandbox, to_value!({ "input": patch })).await;
        assert!(
            msg.contents[0]
                .as_value()
                .unwrap()
                .pointer("/ok")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            "result: {:?}",
            msg.contents[0]
        );
        assert_eq!(
            String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap()).unwrap(),
            "A\nb\nc\nD\ne\n"
        );
    }

    fn patch_file(content: &str, patch: &str) -> anyhow::Result<String> {
        let ops = parse_patch(patch)?;
        let [PatchOp::Update { path, hunks, .. }] = &ops[..] else {
            panic!("expected one Update, got {ops:?}");
        };
        apply_hunks(path, content.to_string(), hunks)
    }

    #[test]
    fn test_apply_patch_anchors_pick_the_occurrence() {
        let content =
            "class A:\n    def f():\n        x = 1\nclass B:\n    def f():\n        x = 1\n";
        let patch = "*** Begin Patch\n*** Update File: m.py\n@@ class B:\n@@     def f():\n-        x = 1\n+        x = 2\n*** End Patch";
        assert_eq!(
            patch_file(content, patch).unwrap(),
            "class A:\n    def f():\n        x = 1\nclass B:\n    def f():\n        x = 2\n"
        );
        let ambiguous = "*** Begin Patch\n*** Update File: m.py\n@@\n-        x = 1\n+        x = 2\n*** End Patch";
        assert!(patch_file(content, ambiguous).is_err());
    }

    #[test]
    fn test_apply_patch_end_of_file_and_insertion() {
        let content = "a\nb\na\n";
        let patch =
            "*** Begin Patch\n*** Update File: f\n@@\n-a\n+A\n*** End of File\n*** End Patch";
        assert_eq!(patch_file(content, patch).unwrap(), "a\nb\nA\n");

        let insert = "*** Begin Patch\n*** Update File: f\n@@ b\n+inserted\n*** End Patch";
        assert_eq!(patch_file(content, insert).unwrap(), "a\nb\ninserted\na\n");

        let append = "*** Begin Patch\n*** Update File: f\n@@\n+tail\n*** End Patch";
        assert_eq!(patch_file("a", append).unwrap(), "a\ntail\n");
    }

    /// `content` patched with one hunk, given as its lines.
    fn patch_hunk(content: &str, hunk: &str) -> anyhow::Result<String> {
        patch_file(
            content,
            &format!("*** Begin Patch\n*** Update File: f\n@@\n{hunk}\n*** End Patch"),
        )
    }

    #[test]
    fn test_apply_patch_matches_whole_lines() {
        // Part of a longer line is not the line.
        assert!(patch_hunk("limit = 100\n", "-limit = 10\n+limit = 20").is_err());
        assert!(patch_hunk("my_limit = 10\n", "-limit = 10\n+limit = 20").is_err());
        // Nor does it make the line ambiguous.
        assert_eq!(
            patch_hunk("limit = 100\nlimit = 10\n", "-limit = 10\n+limit = 20").unwrap(),
            "limit = 100\nlimit = 20\n"
        );
        // Indentation and trailing whitespace may be left out, and stay.
        assert_eq!(
            patch_hunk("def f():\n    x = 1  \n", "-x = 1\n+x = 2").unwrap(),
            "def f():\n    x = 2  \n"
        );
    }

    #[test]
    fn test_apply_patch_removes_and_replaces_lines() {
        assert_eq!(patch_hunk("a\nb\nc\n", "-b").unwrap(), "a\nc\n");
        assert_eq!(patch_hunk("a\n  b\nc\n", "-b").unwrap(), "a\nc\n");
        assert_eq!(patch_hunk("a\nb", "-b").unwrap(), "a\n");
        assert_eq!(patch_hunk("a\nb\n", "-a\n-b").unwrap(), "");
        // A blank line is a line like any other.
        assert_eq!(patch_hunk("a\n\nc\n", "-").unwrap(), "a\nc\n");
        assert_eq!(patch_hunk("a\n\nc\n", "-\n+b").unwrap(), "a\nb\nc\n");
        assert_eq!(patch_hunk("a\nb\nc\n", "-b\n+").unwrap(), "a\n\nc\n");
    }

    #[test]
    fn test_apply_patch_inserts_after_a_last_line_without_a_line_break() {
        let insert = "*** Begin Patch\n*** Update File: f\n@@ b\n+c\n*** End Patch";
        assert_eq!(patch_file("a\nb", insert).unwrap(), "a\nb\nc\n");
    }

    #[test]
    fn test_apply_patch_skips_empty_lines_after_a_hunk() {
        let patch = "*** Begin Patch\n*** Update File: f\n@@\n-a\n+A\n\n@@ b\n+x\n\n*** End Patch";
        assert_eq!(
            patch_file("a\nb\nc\n\nd\n", patch).unwrap(),
            "A\nb\nx\nc\n\nd\n"
        );
    }

    #[test]
    fn test_apply_patch_keeps_crlf_line_breaks() {
        let crlf = "a\r\nb\r\n\r\nc\r\n";
        for (hunk, expected) in [
            (" a\n-b\n+B\n+x", "a\r\nB\r\nx\r\n\r\nc\r\n"),
            ("-b\n-\n c", "a\r\nc\r\n"),
            ("-b\n-", "a\r\nc\r\n"),
            (" b\n \n-c\n+C\n*** End of File", "a\r\nb\r\n\r\nC\r\n"),
            ("@@ a\n+x", "a\r\nx\r\nb\r\n\r\nc\r\n"),
            ("+d\n+e", "a\r\nb\r\n\r\nc\r\nd\r\ne\r\n"),
        ] {
            assert_eq!(patch_hunk(crlf, hunk).unwrap(), expected, "{hunk:?}");
        }
        assert_eq!(patch_hunk("a\r\nb", "+c").unwrap(), "a\r\nb\r\nc\r\n");
    }

    #[test]
    fn test_apply_patch_parses_move_to() {
        let ops = parse_patch(
            "*** Begin Patch\n*** Update File: src/app.py\n*** Move to: src/main.py\n@@ def greet():\n-print(\"Hi\")\n+print(\"Hello, world!\")\n*** Delete File: obsolete.txt\n*** End Patch",
        )
        .unwrap();
        assert!(matches!(
            &ops[..],
            [PatchOp::Update { move_to: Some(to), .. }, PatchOp::Delete { .. }] if to == "src/main.py"
        ));
    }
}
