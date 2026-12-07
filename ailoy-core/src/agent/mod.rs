//! What an agent is ([`AgentSpec`]) and what it carries from one turn to the next
//! ([`AgentState`]), with what a server takes and answers about each.

mod memory;
mod refusal;
mod spec;
mod state;

pub use memory::*;
pub use refusal::*;
pub use spec::*;
pub use state::*;
