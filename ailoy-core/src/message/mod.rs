//! Message, part, and delta types used across the SDK.

mod delta;
mod marshal;
#[allow(clippy::module_inception)]
mod message;
mod message_delta;
mod part;
mod part_delta;
mod tool_result;

pub use delta::{Delta, DeltaError};
pub use marshal::{Marshal, Marshaled, Unmarshal, Unmarshaled};
pub use message::{FinishReason, Message, MessageOutput, Role, TokenUsage, turn_start};
pub use message_delta::{MessageDelta, MessageDeltaOutput, into_messages};
pub use part::{Part, PartFunction, PartImage};
pub use part_delta::{PartDelta, PartDeltaFunction};
pub use tool_result::{StreamingToolOutput, ToolResultDelta};
