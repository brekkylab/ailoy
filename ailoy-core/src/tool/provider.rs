use std::sync::Arc;

use indexmap::IndexMap;

use crate::{
    agent::Refusal,
    tool::{ToolDesc, ToolFunc},
};

/// Describes and makes the tools it offers, where the agent runs.
pub trait ToolSet: Send + Sync {
    /// The description of every tool this set makes.
    fn descs(&self) -> Vec<ToolDesc>;

    /// Make the tool `name`, one of [`descs`](Self::descs). An error fails the run that
    /// asked for it.
    fn make(&self, name: &str) -> anyhow::Result<ToolFunc>;
}

/// A function of this process as a tool: `desc` describes it, and every agent gets `func`.
impl ToolSet for (ToolDesc, ToolFunc) {
    fn descs(&self) -> Vec<ToolDesc> {
        vec![self.0.clone()]
    }

    fn make(&self, name: &str) -> anyhow::Result<ToolFunc> {
        anyhow::ensure!(
            name == self.0.name,
            "this provides '{}', not '{name}'",
            self.0.name
        );
        Ok(self.1.clone())
    }
}

/// The tools a spec may name, each with its description and the set that makes it.
#[derive(Default)]
pub struct ToolProvider {
    /// Each tool's description and the set that makes it, by the tool's name.
    tools: IndexMap<String, (ToolDesc, Arc<dyn ToolSet>)>,
}

impl ToolProvider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Provide each tool `set` describes, in place of one of its name already provided.
    /// Answers their names, which a spec lists to give an agent the tools.
    pub fn set(&mut self, set: impl ToolSet + 'static) -> Vec<String> {
        let set: Arc<dyn ToolSet> = Arc::new(set);
        let descs = set.descs();
        let mut names = Vec::with_capacity(descs.len());
        for desc in descs {
            names.push(desc.name.clone());
            self.tools.insert(desc.name.clone(), (desc, set.clone()));
        }
        names
    }

    /// Stop providing the tool `name`. Answers whether it was provided.
    pub fn remove(&mut self, name: &str) -> bool {
        self.tools.shift_remove(name).is_some()
    }

    /// Stop providing every tool whose name starts with `prefix`. Answers how many there were.
    pub fn remove_by_prefix(&mut self, prefix: &str) -> usize {
        let before = self.tools.len();
        self.tools.retain(|name, _| !name.starts_with(prefix));
        before - self.tools.len()
    }

    /// Whether the tool `name` is provided.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// The description of every tool provided, in the order each name was first provided.
    pub fn descs(&self) -> Vec<ToolDesc> {
        self.tools.values().map(|(desc, _)| desc.clone()).collect()
    }

    /// Make the tool `name` through its set, with the description it is shown to a model by.
    pub fn create(&self, name: &str) -> anyhow::Result<(ToolDesc, ToolFunc)> {
        let (desc, set) = self
            .tools
            .get(name)
            .ok_or_else(|| Refusal::NoTool(name.to_owned()))?;
        Ok((desc.clone(), set.make(name)?))
    }
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;

    use super::*;
    use crate::{datatype::Value, tool::ToolDescBuilder, tool_func};

    fn desc(name: &str) -> ToolDesc {
        ToolDescBuilder::new(name).build()
    }

    /// A tool that answers every call with `answer`.
    fn answering(answer: &'static str) -> ToolFunc {
        tool_func!(|_args: Value| -> Value { Value::string(answer) })
    }

    async fn answer_of(tool: &ToolFunc) -> String {
        let output = tool
            .call_pure(Value::Null, "call")
            .expect("the tool is pure")
            .next()
            .await
            .expect("the tool answers once");
        output.message.contents[0]
            .as_value()
            .and_then(|value| value.as_str())
            .expect("the answer is a string value")
            .to_owned()
    }

    /// Makes no tool: every `make` fails.
    struct Refusing;

    impl ToolSet for Refusing {
        fn descs(&self) -> Vec<ToolDesc> {
            vec![desc("refused")]
        }

        fn make(&self, _: &str) -> anyhow::Result<ToolFunc> {
            Err(anyhow::anyhow!("factory refused"))
        }
    }

    #[test]
    fn test_a_tool_nothing_provides_is_not_made() {
        let err = ToolProvider::new().create("unset").err().unwrap();
        assert_eq!(err.to_string(), "nothing provides the tool 'unset'");
    }

    #[tokio::test]
    async fn test_a_tool_is_made_with_the_description_it_was_set_with() {
        let mut provider = ToolProvider::new();
        let wanted = ToolDescBuilder::new("echo")
            .description("asked for")
            .build();
        let names = provider.set((wanted.clone(), answering("built")));
        assert_eq!(names, ["echo"]);
        assert!(provider.contains("echo"));
        assert_eq!(provider.descs(), std::slice::from_ref(&wanted));

        let (made, tool) = provider.create("echo").unwrap();
        assert_eq!(made, wanted);
        assert_eq!(answer_of(&tool).await, "built");
    }

    #[tokio::test]
    async fn test_a_set_under_a_name_provided_replaces_it() {
        let mut provider = ToolProvider::new();
        provider.set((desc("echo"), answering("first")));
        provider.set((desc("echo"), answering("second")));

        let (_, tool) = provider.create("echo").unwrap();
        assert_eq!(answer_of(&tool).await, "second");
        assert_eq!(provider.descs().len(), 1);
    }

    #[test]
    fn test_a_set_s_error_is_what_making_its_tool_answers() {
        let mut provider = ToolProvider::new();
        provider.set(Refusing);
        let err = provider.create("refused").err().unwrap();
        assert_eq!(err.to_string(), "factory refused");
    }

    #[test]
    fn test_a_function_makes_no_tool_of_another_name() {
        let set = (desc("echo"), answering("built"));
        assert!(set.make("other").is_err());
    }

    #[test]
    fn test_removing_a_tool_answers_whether_it_was_provided() {
        let mut provider = ToolProvider::new();
        provider.set((desc("echo"), answering("removed")));

        assert!(provider.remove("echo"));
        assert!(!provider.remove("echo"));
        assert!(provider.create("echo").is_err());
        assert!(!provider.remove("never_set"));
    }

    #[test]
    fn test_removing_by_a_prefix_leaves_the_other_tools() {
        let mut provider = ToolProvider::new();
        provider.set((desc("server__a"), answering("a")));
        provider.set((desc("server__b"), answering("b")));
        provider.set((desc("other__a"), answering("kept")));

        assert_eq!(provider.remove_by_prefix("no_such_server__"), 0);
        assert_eq!(provider.remove_by_prefix("server__"), 2);
        assert_eq!(provider.remove_by_prefix("server__"), 0);
        assert!(provider.contains("other__a"));
    }
}
