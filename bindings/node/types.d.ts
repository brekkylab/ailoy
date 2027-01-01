// The shapes of the objects ailoy's JavaScript API takes and gives.
//
// Each is the JSON form of the Rust type of the same name, as `serde` writes it — declared
// here only so that an editor can say what the keys are. Nothing checks an object against
// these at runtime; the Rust side does, when the object arrives.

import type { ToolVerdict, TurnVerdict } from './binding'

export type Role = 'system' | 'user' | 'assistant' | 'tool'

/** Anything JSON can hold. */
export type Value = any

export interface TextPart {
  type: 'text'
  text: string
}

export interface PartFunction {
  name: string
  arguments: Value
}

export interface FunctionPart {
  type: 'function'
  id: string
  function: PartFunction
}

export interface ValuePart {
  type: 'value'
  value: Value
}

export interface EmbeddedImage {
  type: 'embedded'
  mime_type: string
  data: Buffer
}

export interface UrlImage {
  type: 'url'
  url: string
}

export interface ImagePart {
  type: 'image'
  image: EmbeddedImage | UrlImage
}

export type Part = TextPart | FunctionPart | ValuePart | ImagePart

export interface Message {
  role: Role
  contents: Array<Part>
  thinking?: string
  tool_calls?: Array<FunctionPart>
  id?: string
  signature?: string
}

/** `{ type: 'stop' }`, `'length'`, `'tool_call'`, or `'refusal'` with a `reason`. */
export interface FinishReason {
  type: 'stop' | 'length' | 'tool_call' | 'refusal'
  reason?: string
}

export interface TokenUsage {
  /** Every token of input the call processed, cached or not. */
  input_tokens: number
  output_tokens: number
  /** The part of `input_tokens` written to a prompt cache. */
  cache_creation_input_tokens?: number
  /** The part of `input_tokens` read from a prompt cache. */
  cache_read_input_tokens?: number
}

/** What `Agent.run` yields: one complete message. */
export interface MessageOutput {
  message: Message
  finish_reason: FinishReason
  usage?: TokenUsage
}

/**
 * A piece of a part: `text`, `function`, `value`, `image` or `null`, with the fields of that
 * part as far as they have arrived.
 */
export interface PartDelta {
  type: 'text' | 'function' | 'value' | 'image' | 'null'
  text?: string
  [field: string]: Value
}

export interface MessageDelta {
  role?: Role
  contents: Array<PartDelta>
  id?: string
  thinking?: string
  tool_calls: Array<PartDelta>
  signature?: string
}

/** What `Agent.runStream` yields. A `finish_reason` marks the end of a message. */
export interface MessageDeltaOutput {
  delta: MessageDelta
  finish_reason: FinishReason | null
  usage: TokenUsage | null
}

export interface ToolDesc {
  name: string
  description?: string
  parameters: Value
  returns?: Value
}

/** One tool call, as a hook is asked of it. */
export interface ToolCall {
  id: string
  name: string
  args: Value
}

/** The last argument of each function of yours that a turn calls. */
export interface CallOptions {
  /** Aborted when the turn is stopped before the function is done. */
  signal: AbortSignal
}

/** The last argument of a pre-hook. */
export interface PreHookOptions extends CallOptions {
  /** Every call of the model's reply, the one asked about included, in the model's order. */
  calls: Array<ToolCall>
}

/** Whether a call runs: a verdict, or nothing to let it. `context` is the run's, or `null`. */
export type ToolPreHook = (
  call: ToolCall,
  context: any,
  options: PreHookOptions,
) => ToolVerdict | null | undefined | void | Promise<ToolVerdict | null | undefined | void>

/** The message to use as the call's result, or nothing to keep it. One that throws withholds it. */
export type ToolPostHook = (
  call: ToolCall,
  result: Message,
  context: any,
  options: CallOptions,
) => Message | null | undefined | void | Promise<Message | null | undefined | void>

/**
 * Whether the turn goes on: a verdict, or nothing to ask the model again. Asked each time every call
 * of the model's reply has its result, so any number of times in a turn, with the turn's messages so
 * far, from its query to those results. One that throws ends the turn with its error.
 */
export type TurnHook = (
  messages: Array<Message>,
  context: any,
  options: CallOptions,
) => TurnVerdict | null | undefined | void | Promise<TurnVerdict | null | undefined | void>

export type ThinkingEffort = 'none' | 'low' | 'medium' | 'high'

export type ServiceTier = 'default' | 'fast'

/** Settings only OpenAI's API takes. */
export interface OpenAiOptions {
  service_tier?: ServiceTier
}

export interface LangModelOptions {
  thinking_effort?: ThinkingEffort
  output_schema?: Value
  openai?: OpenAiOptions
}

/**
 * A folder on this host whose `MEMORY.md` the agent keeps notes on the user in, and how many
 * characters the file may hold (3,000 by default).
 */
export interface Memory {
  dir: string
  limit?: number
}

export interface AgentSpec {
  model: string
  instruction?: string
  tools?: Array<ToolDesc>
  model_options?: LangModelOptions
  web_search_engines?: Array<WebSearchEngine>
  skills?: Array<string>
  memory?: Memory
}

export type Backend = 'cli' | 'api' | 'bedrock' | 'openrouter' | 'self-hosted'

/**
 * The `self-hosted` backend on a server of your own, given to `setLangModelProvider` in
 * place of a backend's name. A model keeps its name; the id the server is sent is the one
 * `models` maps the name to, else the one the server lists that equals `<org>/<name>` or
 * `<name>` alone, ignoring case, else `<org>/<name>` as it is.
 */
export interface LangModelServer {
  backend: 'self-hosted'
  base_url: string
  api_key?: string
  models?: Record<string, string>
}

/**
 * A model of your own, as a factory given to `setLangModelProvider` returns it. Its methods are
 * called with `this` as the model. Without `inferStream`, streaming gives `infer`'s output as
 * one delta.
 */
export interface CustomLangModel {
  infer(
    messages: Array<Message>,
    tools: Array<ToolDesc>,
    options: LangModelOptions,
    call: CallOptions,
  ): MessageOutput | Promise<MessageOutput>
  inferStream?(
    messages: Array<Message>,
    tools: Array<ToolDesc>,
    options: LangModelOptions,
    call: CallOptions,
  ): AsyncIterable<MessageDeltaOutput>
}

export type WebSearchEngine =
  | 'Bing'
  | 'Brave'
  | 'DuckDuckGo'
  | 'Google'
  | 'Mojeek'
  | 'Naver'
  | 'Startpage'
  | 'Yahoo'
  | 'Yandex'
