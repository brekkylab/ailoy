mod apply_patch;
mod edit;
mod imgread;
mod read;
mod read_file;
mod shell;
mod web_fetch;
mod web_search;
mod write;

use std::{borrow::Cow, sync::Arc};

pub use apply_patch::*;
pub use edit::*;
pub use imgread::*;
pub use read::*;
pub use read_file::*;
pub use shell::*;
pub use web_fetch::*;
pub use web_search::*;
pub use write::*;

use crate::tool::ToolFactory;

/// Binary-searches `0..=max` for the largest `n` with `fits(n)`, assuming `fits` stays
/// true below any `n < max` it is true for. `None` when nothing fits, not even `n == 0`.
fn largest_fitting(max: usize, fits: impl Fn(usize) -> bool) -> Option<usize> {
    if fits(max) {
        return Some(max);
    }
    if !fits(0) {
        return None;
    }
    // `fits(lo)` holds and `fits(hi)` does not.
    let (mut lo, mut hi) = (0, max);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// `text` with the line breaks of a file: CRLF if all of `content`'s are, else as it is.
/// The read tools show lines without their CR, so a model leaves it out of its edits.
fn with_line_breaks_of<'a>(content: &str, text: &'a str) -> Cow<'a, str> {
    let crlf = content.matches("\r\n").count();
    if crlf == 0 || crlf != content.matches('\n').count() || text.contains('\r') {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.replace('\n', "\r\n"))
}

/// Build `(name, factory)` pairs for every built-in tool. The factory takes the
/// [`ToolDesc`](crate::tool::ToolDesc) requested by an agent spec and returns the
/// [`ToolFunc`](crate::tool::ToolFunc) to bind to it.
pub fn get_builtin_tool_factories() -> Vec<(&'static str, ToolFactory)> {
    let shell = get_shell_tool_func();
    let read = get_read_tool_func();
    let read_file = get_read_file_tool_func();
    let imgread = get_imgread_tool_func();
    let write = get_write_tool_func();
    let edit = get_edit_tool_func();
    let apply_patch = get_apply_patch_tool_func();

    vec![
        ("shell", Arc::new(move |_| Ok(shell.clone()))),
        ("read", Arc::new(move |_| Ok(read.clone()))),
        ("read_file", Arc::new(move |_| Ok(read_file.clone()))),
        ("imgread", Arc::new(move |_| Ok(imgread.clone()))),
        ("write", Arc::new(move |_| Ok(write.clone()))),
        ("edit", Arc::new(move |_| Ok(edit.clone()))),
        ("apply_patch", Arc::new(move |_| Ok(apply_patch.clone()))),
        ("web_search", Arc::new(get_web_search_tool_factory(vec![]))),
        ("web_fetch", Arc::new(get_web_fetch_tool_factory())),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_line_breaks_of_a_crlf_file_only() {
        assert_eq!(with_line_breaks_of("a\r\nb\r\n", "x\ny"), "x\r\ny");
        assert_eq!(with_line_breaks_of("a\r\nb\r\n", "x\r\ny"), "x\r\ny");
        for content in ["", "a", "a\nb\n", "a\r\nb\n"] {
            assert_eq!(with_line_breaks_of(content, "x\ny"), "x\ny", "{content:?}");
        }
    }

    #[test]
    fn largest_fitting_finds_the_last_n_that_fits() {
        for max in 0..=12 {
            // `fits(n)` holds for `n < fitting`.
            for fitting in 0..=14 {
                assert_eq!(
                    largest_fitting(max, |n| n < fitting),
                    fitting.checked_sub(1).map(|last| last.min(max)),
                    "max {max}, {fitting} fitting"
                );
                // `max` fits too, whether or not the `n` below it does.
                assert_eq!(
                    largest_fitting(max, |n| n < fitting || n == max),
                    Some(max),
                    "max {max}, {fitting} fitting and max"
                );
            }
        }
    }
}
