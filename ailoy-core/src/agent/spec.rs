use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    agent::{Memory, Refusal},
    datatype::Value,
    model::{LangModelOptions, ModelKeyProvider, ThinkingEffort},
};

/// What makes an agent distinct: its model, instruction, tools and sandbox.
///
/// It names what the agent uses and holds none of it: where the agent runs, the model is built
/// from its desc, each tool from its name, and each session's sandbox from its args.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AgentSpec {
    /// The model's desc, `<org>` or `<org>/<name>` (e.g. `"anthropic/claude-sonnet-5-5"`).
    pub model: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_options: Option<LangModelOptions>,

    /// System prompt that shapes how the model works.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,

    /// The names of the tools exposed to the model. Where the agent runs has to provide each:
    /// its `ToolProvider` describes it to the model and makes it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<String>,

    /// Skill directories in the sandbox, each holding a `SKILL.md`. See
    /// [`skill`](Self::skill).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<String>,

    /// The folder on the host the agent runs on whose `MEMORY.md` the agent keeps notes on the
    /// user in. See [`memory`](Self::memory).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<Memory>,

    /// The sandbox each of the agent's sessions works in; none, for an agent without one. It
    /// brings a shell and file tools there, in the style of the model's org, but for any `tools`
    /// names itself; and with virtx's `browser` abin among its `abins`, the browser tools:
    /// `browser_navigate`, `browser_click` and the others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<serde_json::Value>")]
    pub sandbox: Option<SandboxSpec>,

    /// The agents, by the names they are kept under, it may spawn as subagents, which brings
    /// `spawn_agent`, `send_message`, `interrupt_agent` and `kill_agent`. A subagent runs as its
    /// own spec, with a sandbox of its own if that has one, and spawns none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subagents: Vec<String>,

    /// What the agent does, shown to an agent that may spawn it, to choose by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// How old tool results are truncated in the history as each turn begins.
    #[serde(default)]
    pub truncation: TruncationPolicy,
}

impl AgentSpec {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            model_options: None,
            instruction: None,
            tools: Vec::new(),
            skills: Vec::new(),
            memory: None,
            sandbox: None,
            subagents: Vec::new(),
            description: None,
            truncation: TruncationPolicy::default(),
        }
    }

    pub fn instruction(mut self, inst: impl Into<String>) -> Self {
        self.instruction = Some(inst.into());
        self
    }

    /// Let this agent keep short notes on the user in `MEMORY.md` in the folder `memory`
    /// names on the host the agent runs on: a path such as `/data/agent1`, relative to the
    /// current directory when the agent is built unless absolute. It needs no sandbox.
    ///
    /// Adds the `memory` tool, which writes the notes, and a section at the end of the system
    /// message that shows them as they were when the agent was built, so a change shows from
    /// the next agent on. Building the agent makes the folder, and those on the way to it, and
    /// fails if it cannot, or if [`tools`](Self::tools) has a `memory` tool of its own; the
    /// file is made by the first note. Like skills, the section goes only into the system
    /// message built from the instruction, never into one already in the history.
    pub fn memory(mut self, memory: impl Into<Memory>) -> Self {
        self.memory = Some(memory.into());
        self
    }

    /// Give this agent the skill in `dir`, a directory in the sandbox holding a `SKILL.md`.
    ///
    /// At construction the frontmatter `name` and `description` are read through the
    /// console and listed in the system message with the skill's location; the agent reads
    /// the rest itself, so it needs a console and a file-reading tool.
    ///
    /// Skills are added only to the instruction-built system message, never to one already
    /// in the history.
    pub fn skill(mut self, dir: impl Into<String>) -> Self {
        self.skills.push(dir.into());
        self
    }

    /// Truncate old tool results in the history by `policy`. See [`TruncationPolicy`].
    pub fn truncation(mut self, policy: TruncationPolicy) -> Self {
        self.truncation = policy;
        self
    }

    pub fn tool(mut self, name: impl Into<String>) -> Self {
        self.tools.push(name.into());
        self
    }

    pub fn tools(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tools.extend(names.into_iter().map(Into::into));
        self
    }

    /// Spawn the agents `names` as subagents. See [`subagents`](Self::subagents).
    pub fn subagents(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.subagents = names.into_iter().map(Into::into).collect();
        self
    }

    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Work in a sandbox made as `sandbox` says. See [`sandbox`](Self::sandbox).
    pub fn sandbox(mut self, sandbox: SandboxSpec) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    /// The sandbox a session of `user` in `project` works in, `{user}` in its volumes' names
    /// replaced by `<project>.<user>`, each byte of either but an ASCII letter or digit spelled
    /// `_xx` in hex, so any user makes a name virtx takes and no two users, of one project or
    /// two, make one name: refused where a volume's name has it and there is no user.
    pub fn sandbox_of(
        &self,
        project: &str,
        user: Option<&str>,
    ) -> Result<Option<SandboxSpec>, Refusal> {
        let spell = |name: &str| -> String {
            (name.bytes())
                .map(|b| match b.is_ascii_alphanumeric() {
                    true => (b as char).to_string(),
                    false => format!("_{b:02x}"),
                })
                .collect()
        };
        let Some(mut args) = self.sandbox.clone() else {
            return Ok(None);
        };
        for volume in &mut args.volumes {
            if volume.volume.contains("{user}") {
                let user = user.ok_or(Refusal::NoUser)?;
                let spelled = format!("{}.{}", spell(project), spell(user));
                volume.volume = volume.volume.replace("{user}", &spelled);
            }
        }
        Ok(Some(args))
    }

    /// Add `web_search`, unless the spec has it. How it searches is set where the agent runs.
    pub fn web_search_tool(self) -> Self {
        self.tool_once("web_search")
    }

    /// Add `web_fetch`, unless the spec has it: one `url` per call, long bodies paged through
    /// `offset`, at most one request per second per host.
    pub fn web_fetch_tool(self) -> Self {
        self.tool_once("web_fetch")
    }

    fn tool_once(mut self, name: &str) -> Self {
        if !self.tools.iter().any(|t| t == name) {
            self.tools.push(name.to_owned());
        }
        self
    }

    pub fn thinking_effort(mut self, effort: ThinkingEffort) -> Self {
        self.model_options
            .get_or_insert_with(LangModelOptions::default)
            .thinking_effort = Some(effort);
        self
    }

    /// JSON schema the model's answers must match.
    pub fn output_schema(mut self, schema: Value) -> Self {
        self.model_options
            .get_or_insert_with(LangModelOptions::default)
            .output_schema = Some(schema);
        self
    }
}

/// What keeping an agent on a server takes: `PUT /agents/{name}`'s body.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AgentPutArgs {
    /// What the agent is. The server has to provide the model and each tool it names.
    pub spec: AgentSpec,

    /// Which end provides the key the agent's model is called with.
    #[serde(default)]
    pub model_key_provider: ModelKeyProvider,
}

impl AgentPutArgs {
    /// `spec`, its model called with its project's key.
    pub fn new(spec: AgentSpec) -> Self {
        Self {
            spec,
            model_key_provider: ModelKeyProvider::default(),
        }
    }

    pub fn model_key_provider(mut self, provider: ModelKeyProvider) -> Self {
        self.model_key_provider = provider;
        self
    }
}

/// An agent a server keeps, as the server answers it.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AgentListOutputItem {
    /// The name the agent is kept under, and run by.
    pub name: String,

    /// What the agent is.
    pub spec: AgentSpec,

    /// Which end provides the key the agent's model is called with.
    pub model_key_provider: ModelKeyProvider,
}

impl AgentListOutputItem {
    /// The agent `args` describes, kept under `name`.
    pub fn new(name: String, args: AgentPutArgs) -> Self {
        AgentListOutputItem {
            name,
            spec: args.spec,
            model_key_provider: args.model_key_provider,
        }
    }
}

/// A version of an agent, as the server lists it: one is kept each time the agent is put.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AgentVersionListOutputItem {
    /// Its number, from 1, one more than the version before it.
    pub version: u64,
}

/// The sandbox each of an agent's sessions works in: the image it is made of, what runs in it
/// in the background, and the rest of what virtx's `POST /sandboxes/` takes, but a name, which
/// one session's sandbox alone could have.
///
/// `{user}` in a volume's name is the session's user, so each user has a volume of their own.
/// A volume virtx does not have is made, empty, as a session is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxSpec {
    /// The recipe of the image its root filesystem is built on, built where virtx has no image
    /// of it, so the spec alone says what the sandbox is wherever it is made. As JSON, as virtx
    /// writes a recipe: `{"v": 1, "base": "python:3.12-slim", "steps": [{"run": "…"}]}`.
    pub image: virtx_core::Recipe,

    /// Commands started in the background once it is made, each an argv with no shell. None is
    /// waited on: the session starts as they do.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub processes: Vec<Vec<String>>,

    /// Whether its processes reach a network at all.
    #[serde(default = "on", skip_serializing_if = "is_on")]
    pub network: bool,

    /// Ports in it to open, each a number or a [`virtx_core::PortSpec`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ports: Vec<virtx_core::PortSpec>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vcpus: Option<u8>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<u32>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_gib: Option<u32>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<bool>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_memory_mib: Option<u32>,

    /// The volumes mounted into it, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub volumes: Vec<virtx_core::SandboxVolume>,

    /// virtx's own programs it gets at `/abin`, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub abins: Vec<String>,

    /// The browser its browser tools drive.
    #[serde(default, skip_serializing_if = "SandboxBrowser::is_sandbox")]
    pub browser: SandboxBrowser,
}

/// The browser a session's browser tools drive, the tools alike for either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxBrowser {
    /// The `browser` abin's own Chromium, in the sandbox.
    #[default]
    Sandbox,
    /// The user's Chrome, connected by the Ailoy extension: until it is, a call is answered
    /// that it is not connected.
    User,
}

impl SandboxBrowser {
    fn is_sandbox(&self) -> bool {
        *self == SandboxBrowser::Sandbox
    }
}

fn on() -> bool {
    true
}

fn is_on(b: &bool) -> bool {
    *b
}

impl SandboxSpec {
    /// A sandbox of the image built of `image`, with everything else left to virtx.
    pub fn new(image: virtx_core::Recipe) -> Self {
        Self {
            image,
            processes: Vec::new(),
            network: true,
            ports: Vec::new(),
            vcpus: None,
            memory_mib: None,
            disk_gib: None,
            gpu: None,
            gpu_memory_mib: None,
            volumes: Vec::new(),
            abins: Vec::new(),
            browser: SandboxBrowser::Sandbox,
        }
    }

    /// Start `cmd` in the background once it is made. See [`processes`](Self::processes).
    pub fn process(mut self, cmd: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.processes
            .push(cmd.into_iter().map(Into::into).collect());
        self
    }

    pub fn network(mut self, network: bool) -> Self {
        self.network = network;
        self
    }

    /// Open `port`, beside those given before.
    pub fn port(mut self, port: impl Into<virtx_core::PortSpec>) -> Self {
        self.ports.push(port.into());
        self
    }

    pub fn vcpus(mut self, vcpus: u8) -> Self {
        self.vcpus = Some(vcpus);
        self
    }

    pub fn memory_mib(mut self, mib: u32) -> Self {
        self.memory_mib = Some(mib);
        self
    }

    pub fn disk_gib(mut self, gib: u32) -> Self {
        self.disk_gib = Some(gib);
        self
    }

    pub fn gpu(mut self, gpu: bool) -> Self {
        self.gpu = Some(gpu);
        self
    }

    pub fn gpu_memory_mib(mut self, mib: u32) -> Self {
        self.gpu_memory_mib = Some(mib);
        self
    }

    /// Mount the volume `name` at `path`, after those given before.
    pub fn volume(mut self, name: impl Into<String>, path: impl Into<String>) -> Self {
        self.volumes.push(virtx_core::SandboxVolume {
            volume: name.into(),
            path: path.into(),
            readonly: false,
        });
        self
    }

    /// Mount the volume `name` read-only at `path`, as [`volume`](Self::volume) does.
    pub fn readonly_volume(self, name: impl Into<String>, path: impl Into<String>) -> Self {
        let mut spec = self.volume(name, path);
        spec.volumes.last_mut().unwrap().readonly = true;
        spec
    }

    /// Give it virtx's program `name` at `/abin`, beside those given before.
    pub fn abin(mut self, name: impl Into<String>) -> Self {
        self.abins.push(name.into());
        self
    }

    pub fn browser(mut self, browser: SandboxBrowser) -> Self {
        self.browser = browser;
        self
    }

    /// What virtx's `POST /sandboxes/` takes to make it of `image`, the image built of its
    /// [`image`](Self::image) on virtx.
    pub fn create_args(&self, image: virtx_core::ImageName) -> virtx_core::SandboxCreateArgs {
        let mut args = virtx_core::SandboxCreateArgs::new(image);
        args.network = self.network;
        args.ports = self.ports.clone();
        args.vcpus = self.vcpus;
        args.memory_mib = self.memory_mib;
        args.disk_gib = self.disk_gib;
        args.gpu = self.gpu;
        args.gpu_memory_mib = self.gpu_memory_mib;
        args.volumes = self.volumes.clone();
        args.abins = self.abins.clone();
        if self.browser == SandboxBrowser::User {
            args.ports.push(virtx_core::PortSpec {
                port: crate::browser::USER_BROWSER_PORT,
                on: virtx_core::PortSide::Local,
                label: Some("the user's browser".into()),
            });
        }
        args
    }
}

/// How old tool results in an agent's history are replaced by placeholders as each turn
/// begins, so a long run stays within the model's context window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct TruncationPolicy {
    /// The input tokens of the last model call past which old tool results are replaced.
    /// `0`, the default, turns this off.
    pub max_input_tokens: u64,
    /// The latest user turns whose tool results are left as they are. The turn just begun
    /// is always one of them, so `0` acts as `1`.
    pub preserve_recent_turns: usize,
    /// Images in tool results the history may hold; past it, the oldest are replaced.
    /// `0` turns this off.
    pub max_images: usize,
    /// Images in tool results left once `max_images` is passed.
    pub preserve_recent_images: usize,
}

impl Default for TruncationPolicy {
    fn default() -> Self {
        Self {
            max_input_tokens: 0,
            preserve_recent_turns: 3,
            max_images: 30,
            preserve_recent_images: 10,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_spec_roundtrip() {
        let spec = AgentSpec::new("anthropic/claude-sonnet-5-5")
            .instruction("Be brief.")
            .thinking_effort(ThinkingEffort::Low)
            .tool("web_search")
            .truncation(TruncationPolicy {
                max_input_tokens: 50_000,
                ..Default::default()
            });
        let json = serde_json::to_string(&spec).unwrap();
        let back: AgentSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back.model, "anthropic/claude-sonnet-5-5");
        assert_eq!(
            back.model_options.as_ref().unwrap().thinking_effort,
            Some(ThinkingEffort::Low)
        );
        assert_eq!(back.tools, ["web_search"]);
        assert_eq!(back.truncation.max_input_tokens, 50_000);
    }

    #[test]
    fn test_the_key_is_the_project_s_unless_said() {
        let args: AgentPutArgs =
            serde_json::from_str(r#"{"spec": {"model": "anthropic"}}"#).unwrap();
        assert_eq!(args.model_key_provider, ModelKeyProvider::Project);
        // As it was spelled before projects had keys of their own.
        let args = r#"{"spec": {"model": "anthropic"}, "model_key_provider": "server"}"#;
        let args: AgentPutArgs = serde_json::from_str(args).unwrap();
        assert_eq!(args.model_key_provider, ModelKeyProvider::Project);
    }

    #[test]
    fn test_web_tools_are_added_once() {
        let spec = AgentSpec::new("anthropic")
            .web_search_tool()
            .web_fetch_tool()
            .web_search_tool();
        assert_eq!(spec.tools, ["web_search", "web_fetch"]);
    }

    /// A volume named by its user is the session's user's, and refused a session without one.
    #[test]
    fn test_a_user_s_volume_is_named_by_the_user() {
        let mut sandbox = SandboxSpec::new(virtx_core::Recipe::new("python:3.12-slim"));
        sandbox.volumes = serde_json::from_value(serde_json::json!([
            {"volume": "shared", "path": "/data", "readonly": true},
            {"volume": "home-{user}", "path": "/home"},
        ]))
        .unwrap();
        let spec = AgentSpec::new("anthropic").sandbox(sandbox);

        let made = spec.sandbox_of("p", Some("u1")).unwrap().unwrap();
        let names: Vec<&str> = made.volumes.iter().map(|v| v.volume.as_str()).collect();
        assert_eq!(names, ["shared", "home-p.u1"]);
        let made = spec
            .sandbox_of("my.app", Some("auth0|a_b"))
            .unwrap()
            .unwrap();
        assert_eq!(made.volumes[1].volume, "home-my_2eapp.auth0_7ca_5fb");
        assert_eq!(spec.sandbox_of("p", None).err(), Some(Refusal::NoUser));
        let none = AgentSpec::new("anthropic").sandbox_of("p", None);
        assert!(none.unwrap().is_none());
    }

    /// A sandbox whose browser is the user's is made with the port on local it is reached at,
    /// and says so; one of its own says nothing of its browser.
    #[test]
    fn test_a_user_s_browser_is_reached_at_a_port_on_local() {
        let image = virtx_core::ImageName::Tag { tag: "t".into() };
        let sandbox = SandboxSpec::new(virtx_core::Recipe::new("python:3.12-slim"));
        let json = serde_json::to_value(&sandbox).unwrap();
        assert!(json.get("browser").is_none());
        assert!(sandbox.create_args(image.clone()).ports.is_empty());

        let sandbox = sandbox.browser(SandboxBrowser::User);
        let json = serde_json::to_value(&sandbox).unwrap();
        assert_eq!(json["browser"], "user");
        assert_eq!(
            serde_json::from_value::<SandboxSpec>(json).unwrap(),
            sandbox
        );
        let ports = sandbox.create_args(image).ports;
        assert_eq!(ports.len(), 1);
        assert_eq!(ports[0].port, crate::browser::USER_BROWSER_PORT);
        assert_eq!(ports[0].on, virtx_core::PortSide::Local);
    }

    /// A sandbox's image is a recipe the spec carries whole.
    #[test]
    fn test_a_sandbox_s_image_is_its_recipe() {
        let spec: SandboxSpec = serde_json::from_value(serde_json::json!({
            "image": {"v": 1, "base": "python:3.12-slim", "steps": [{"run": "pip install numpy"}]},
            "processes": [["sh", "-c", "python -m http.server 8000"]],
            "ports": [8000],
        }))
        .unwrap();
        let recipe = virtx_core::Recipe::new("python:3.12-slim").step("pip install numpy");
        assert_eq!(spec.image, recipe);
        assert_eq!(spec.processes[0][0], "sh");
        assert!(spec.network);

        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(serde_json::from_value::<SandboxSpec>(json).unwrap(), spec);
        let image = virtx_core::ImageName::Tag {
            tag: "built:1".into(),
        };
        let args = spec.create_args(image.clone());
        assert_eq!(args.image, image);
        assert!(args.name.is_none());
    }

    /// A spec saved without `truncation` loads with the default policy.
    #[test]
    fn test_spec_without_truncation_takes_the_default() {
        let spec: AgentSpec = serde_json::from_str(r#"{"model": "anthropic"}"#).unwrap();
        assert_eq!(spec.truncation, TruncationPolicy::default());
    }
}
