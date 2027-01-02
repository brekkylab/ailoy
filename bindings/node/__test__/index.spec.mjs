import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

const require = createRequire(import.meta.url)
const ailoy = require('../index.js')
const virtx = require('@brekkylab/virtx')
const {
  Agent,
  AgentBuilder,
  LangModel,
  registerTool,
  getLangModelProvider,
  removeLangModelProvider,
  removeToolProvider,
  setLangModelProvider,
  setToolProvider,
  ToolVerdict,
  TurnVerdict,
} = ailoy
const { Client } = virtx

// ---- the sandbox, from @brekkylab/virtx -----------------------------------------------------

test('virtx is a dependency, not re-exported', () => {
  assert.equal(ailoy.Sandbox, undefined)
  assert.equal(typeof Client, 'function')
})

test('an agent takes only a virtx sandbox', () => {
  const invalidSandbox = {
    code: 'INVALID_ARG',
    message: 'expected a Sandbox from @brekkylab/virtx',
  }
  for (const value of [undefined, null, 42, [], {}]) {
    assert.throws(() => new AgentBuilder('any/model').sandbox(value), invalidSandbox)
  }
})

// ---- the builder and the registries --------------------------------------------------------

test('a builder is spent by build()', async () => {
  const builder = new AgentBuilder('no-such-org/model')
  await assert.rejects(builder.build(), { code: 'AILOY_ERROR' })
  assert.throws(() => builder.instruction('again'), { code: 'INVALID_ARG' })
})

test('an unserved model is refused', async () => {
  await assert.rejects(new AgentBuilder('nobody/serves-this').build(), { code: 'AILOY_ERROR' })
})

test('a thinking effort of none is taken', () => {
  assert.doesNotThrow(() => new AgentBuilder('m').thinkingEffort('none'))
})

test('an unknown thinking effort is refused', () => {
  assert.throws(() => new AgentBuilder('m').thinkingEffort('extreme'), {
    code: 'INVALID_ARG',
    message: /thinking effort/,
  })
})

test('an unknown service tier is refused', () => {
  new AgentBuilder('m').openaiOptions({ service_tier: 'fast' })
  assert.throws(() => new AgentBuilder('m').openaiOptions({ service_tier: 'warp' }), {
    code: 'INVALID_ARG',
    message: /openai options/,
  })
  assert.throws(() => new AgentBuilder('m').openaiOptions({ serviceTier: 'fast' }), {
    code: 'INVALID_ARG',
    message: /serviceTier/,
  })
})

test("openai options are refused off OpenAI's API", async (t) => {
  const org = 'openai-options'
  setLangModelProvider(org, { backend: 'self-hosted', base_url: 'http://127.0.0.1:9/v1' })
  t.after(() => removeLangModelProvider(org))
  const builder = new AgentBuilder(`${org}/m`).openaiOptions({ service_tier: 'fast' })
  await assert.rejects(builder.build(), { code: 'AILOY_ERROR', message: /openai options/ })
})

test('an unregistered tool is refused', async (t) => {
  setLangModelProvider('tooled-missing', (org, name) => new Echo(name))
  t.after(() => removeLangModelProvider('tooled-missing'))
  const missing = { name: 'missing', parameters: { type: 'object' } }

  await assert.rejects(new AgentBuilder('tooled-missing/model').tool(missing).build(), { code: 'AILOY_ERROR' })
})

test('registerTool refuses a tool description without a name', () => {
  assert.throws(() => registerTool({ description: 'no name' }, () => null), {
    code: 'INVALID_ARG',
    message: /not a tool description: missing field `name`/,
  })
})

test('an object that does not fit says what was expected', () => {
  assert.throws(() => new AgentBuilder('m').tool({ description: 'no name' }), {
    code: 'INVALID_ARG',
    message: /not a tool description/,
  })
})

test('a tool func that is not a function is refused', () => {
  const refused = { code: 'INVALID_ARG', message: /a tool's func has to be a function/ }
  assert.throws(() => registerTool({ name: 'x', parameters: {} }, 'not callable'), refused)
  assert.throws(() => setToolProvider('x', 'not callable'), refused)
})

/**
 * Run the models of `org` on the self-hosted backend, against a port nothing listens
 * on, for an agent that is built but never asked.
 */
const serveNowhere = (org) => {
  process.env.SELF_HOSTED_BASE_URL = 'http://127.0.0.1:9/v1'
  setLangModelProvider(org, 'self-hosted')
}

test('a browser connects only when used, and needs no console', async () => {
  serveNowhere('fake-browser')
  const agent = await new AgentBuilder('fake-browser/model').browser({ startUrl: 'https://example.com' }).build()
  await agent.close()
})

test('a user browser is a name or a directory', () => {
  new AgentBuilder('m').browser({ userBrowser: 'edge' })
  new AgentBuilder('m').browser({ userBrowser: { userDataDir: '/nonexistent' } })
  assert.throws(() => new AgentBuilder('m').browser({ userBrowser: 'edgee' }), { code: 'INVALID_ARG', message: /chrome-beta/ })
})

test('a browser can be less careful', () => {
  new AgentBuilder('m').browser({ careful: false })
  new AgentBuilder('m').browser({ careful: true, userBrowser: { userDataDir: '/nonexistent' } })
})

test('an isolated browser has options of its own', async () => {
  serveNowhere('fake-browser')
  const agent = await new AgentBuilder('fake-browser/model')
    .browser({ isolated: true, headless: true, executable: '/nonexistent/chrome', profile: '/nonexistent/profile' })
    .build()
  await agent.close()
  await assert.rejects(new AgentBuilder('fake-browser/model').browser({ headless: true }).build(), {
    message: /Browser::isolated/,
  })
})

test('an isolated browser opens this machine only when told', async () => {
  serveNowhere('fake-browser')
  const build = (options) => new AgentBuilder('fake-browser/model').browser(options).build()
  const startUrl = 'http://localhost:3000'
  await assert.rejects(build({ isolated: true, startUrl }), { message: /private_network/ })
  const agent = await build({ isolated: true, privateNetwork: true, startUrl })
  await agent.close()
  await assert.rejects(build({ privateNetwork: true }), { message: /Browser::isolated/ })
})

test('an agent without a browser cannot start one', async () => {
  serveNowhere('fake-browser')
  const agent = await new AgentBuilder('fake-browser/model').build()
  await assert.rejects(agent.startBrowser(), { code: 'AILOY_ERROR', message: /no browser/ })
  await agent.close()
  await assert.rejects(agent.startBrowser(), { message: /closed/ })
})

// ---- a turn, against a model served from this process --------------------------------------

/** The last message's text, or the tool results it carries. */
const lastContent = (messages) => {
  const last = messages[messages.length - 1]
  return typeof last.content === 'string' ? last.content : JSON.stringify(last.content)
}

/**
 * An OpenAI-compatible chat-completions server that asks for `call` (`add(2, 3)` unless told
 * otherwise) and then says what the tool answered — in one JSON body, or as a stream of events
 * when asked for one, as vLLM always does.
 */
const fakeModel = (call = { name: 'add', arguments: { a: 2, b: 3 } }) =>
  new Promise((resolve) => {
    const server = createServer((req, res) => {
      if (req.method === 'GET') {
        res.setHeader('content-type', 'application/json')
        res.end(JSON.stringify({ data: server.listed.map((id) => ({ id })) }))
        return
      }
      let body = ''
      req.on('data', (chunk) => (body += chunk))
      req.on('end', () => {
        const { model, messages, stream } = JSON.parse(body)
        server.seen.push([model, req.headers.authorization ?? null])
        const answered = messages[messages.length - 1].role === 'tool'
        const message = answered
          ? { role: 'assistant', content: `the tool said ${lastContent(messages)}` }
          : {
              role: 'assistant',
              content: null,
              tool_calls: [
                {
                  id: 'call_1',
                  type: 'function',
                  function: { name: call.name, arguments: JSON.stringify(call.arguments) },
                },
              ],
            }
        const finish_reason = answered ? 'stop' : 'tool_calls'
        const usage = { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 }
        if (!stream) {
          res.setHeader('content-type', 'application/json')
          res.end(JSON.stringify({ choices: [{ index: 0, message, finish_reason }], usage }))
          return
        }
        res.setHeader('content-type', 'text/event-stream')
        const send = (data) => res.write(`data: ${JSON.stringify(data)}\n\n`)
        const delta = { ...message }
        if (delta.tool_calls) delta.tool_calls = delta.tool_calls.map((c, index) => ({ index, ...c }))
        send({ choices: [{ index: 0, delta, finish_reason: null }] })
        send({ choices: [{ index: 0, delta: {}, finish_reason }] })
        send({ choices: [], usage })
        res.end('data: [DONE]\n\n')
      })
    })
    // Every request's model id and `authorization` header, as sent.
    server.seen = []
    // The ids `GET /v1/models` lists.
    server.listed = []
    server.listen(0, '127.0.0.1', () => resolve(server))
  })

/**
 * Run the models of `org` on the self-hosted backend, against `server`. The backend
 * reads its server from the environment when a model is built, so the agent or model is built
 * right after.
 */
const serve = (org, server) => {
  process.env.SELF_HOSTED_BASE_URL = `http://127.0.0.1:${server.address().port}/v1`
  setLangModelProvider(org, 'self-hosted')
}

const ADD = {
  name: 'add',
  description: 'Add two numbers.',
  parameters: {
    type: 'object',
    properties: { a: { type: 'number' }, b: { type: 'number' } },
    required: ['a', 'b'],
  },
}

test('a turn calls a JavaScript tool and answers with what it said', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)

  const calls = []
  const desc = registerTool(ADD, async ({ a, b }) => {
    calls.push([a, b])
    return a + b
  })

  const agent = await new AgentBuilder('fake/model').tool(desc).build()
  try {
    const outputs = []
    for await (const output of agent.run('what is 2 + 3?')) outputs.push(output)

    assert.deepEqual(calls, [[2, 3]])
    assert.deepEqual(
      outputs.map((o) => o.message.role),
      ['assistant', 'tool', 'assistant'],
    )
    assert.equal(outputs[1].message.contents[0].value, 5)
    assert.match(outputs[2].message.contents[0].text, /5/)
    assert.equal(agent.history.length, 4)

    // The same turn, streamed.
    const deltas = []
    for await (const delta of agent.runStream('and again?')) deltas.push(delta)
    assert.ok(deltas.some((d) => d.finish_reason?.type === 'tool_call'))
    assert.deepEqual(calls, [[2, 3], [2, 3]])
  } finally {
    await agent.close()
  }
  await assert.rejects(agent.run('closed').next(), { code: 'AILOY_ERROR' })
})

test('a tool that throws answers with the error, and the turn goes on', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake-throws', server)
  const desc = registerTool(ADD, () => {
    throw new Error('no adding today')
  })

  const agent = await Agent.fromSpec({ model: 'fake-throws/model', tools: [desc] })
  const outputs = []
  for await (const output of agent.run({ role: 'user', contents: [{ type: 'text', text: '2 + 3?' }] })) {
    outputs.push(output)
  }
  assert.deepEqual(outputs[1].message.contents, [{ type: 'text', text: 'error: no adding today' }])
  assert.equal(outputs.length, 3)
})

test('breaking out of a turn ends it where it stands', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake-break', server)
  const calls = []
  const desc = registerTool(ADD, ({ a, b }) => {
    calls.push([a, b])
    return a + b
  })

  const agent = await new AgentBuilder('fake-break/model').tool(desc).build()
  for await (const output of agent.run('2 + 3?')) {
    assert.equal(output.message.role, 'assistant')
    break
  }
  assert.deepEqual(calls, [])
  // The agent is free again for the next turn.
  assert.ok(Array.isArray(agent.history))
})

test('a server of your own keeps the desc', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  const base_url = `http://127.0.0.1:${server.address().port}/v1`
  setLangModelProvider('meta-llama', {
    backend: 'self-hosted',
    base_url,
    api_key: 'k',
    models: { 'Llama-3.3-70B-Instruct': 'llama3.3:70b' },
  })
  setLangModelProvider('Qwen', { backend: 'self-hosted', base_url })
  try {
    assert.equal(getLangModelProvider('meta-llama/Llama-3.3-70B-Instruct'), 'self-hosted')
    server.listed = ['qwen/qwen3-8b', 'qwen3.5-27b']
    const messages = [{ role: 'user', contents: [{ type: 'text', text: 'hi' }] }]
    for (const desc of [
      'meta-llama/Llama-3.3-70B-Instruct',
      'meta-llama/Llama-3.1-8B-Instruct',
      'Qwen/Qwen3-8B',
      'Qwen/Qwen3.5-27B',
    ]) {
      await (await LangModel.create(desc)).infer(messages)
    }
    // The server is sent its own id for the model: mapped by `models`, listed by the server
    // for the desc or the name alone, or the desc as it is.
    assert.deepEqual(server.seen, [
      ['llama3.3:70b', 'Bearer k'],
      ['meta-llama/Llama-3.1-8B-Instruct', 'Bearer k'],
      ['qwen/qwen3-8b', null],
      ['qwen3.5-27b', null],
    ])
  } finally {
    removeLangModelProvider('meta-llama')
    setLangModelProvider('Qwen', 'api')
  }

  assert.throws(() => setLangModelProvider('x', { backend: 'cli', base_url }), {
    code: 'INVALID_ARG',
    message: /self-hosted/,
  })
  assert.throws(() => setLangModelProvider('x', { backend: 'self-hosted' }), { code: 'INVALID_ARG', message: /base_url/ })
  assert.throws(() => setLangModelProvider('x', { backend: 'self-hosted', baseUrl: base_url }), {
    code: 'INVALID_ARG',
    message: /baseUrl/,
  })
  assert.throws(() => setLangModelProvider('x', { backend: 'self-hosted', base_url: '' }), {
    code: 'INVALID_ARG',
    message: /base_url/,
  })
  assert.throws(() => setLangModelProvider('x', { backend: 'self-hosted', base_url, models: ['a'] }), {
    code: 'INVALID_ARG',
  })
  assert.equal(getLangModelProvider('x'), null)
})

test('the self-hosted backend reads its server from the environment', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  setLangModelProvider('env-served', 'self-hosted')
  const messages = [{ role: 'user', contents: [{ type: 'text', text: 'hi' }] }]
  try {
    delete process.env.SELF_HOSTED_BASE_URL
    await assert.rejects(LangModel.create('env-served/model'), { message: /SELF_HOSTED_BASE_URL/ })

    process.env.SELF_HOSTED_BASE_URL = `http://127.0.0.1:${server.address().port}/v1`
    await (await LangModel.create('env-served/model')).infer(messages)
    assert.deepEqual(server.seen, [['env-served/model', null]])
  } finally {
    delete process.env.SELF_HOSTED_BASE_URL
    removeLangModelProvider('env-served')
  }
})

test('a model runs without an agent', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake-model', server)
  const model = await LangModel.create('fake-model/model')

  const messages = [{ role: 'user', contents: [{ type: 'text', text: '2 + 3?' }] }]
  const output = await model.infer(messages, [ADD])
  assert.equal(output.finish_reason.type, 'tool_call')
  assert.equal(output.message.tool_calls[0].function.name, 'add')

  const deltas = []
  for await (const delta of model.inferStream(messages, [ADD])) deltas.push(delta)
  assert.ok(deltas.some((d) => d.finish_reason?.type === 'tool_call'))
})

test('a backend that does not exist is refused', () => {
  assert.throws(() => setLangModelProvider('x', 'smoke-signals'), { code: 'INVALID_ARG' })
  assert.throws(() => setLangModelProvider('x', 42), { code: 'INVALID_ARG' })
})

test('an unknown org cannot make a language model', async () => {
  await assert.rejects(LangModel.create('nobody/serves-this'), { code: 'AILOY_ERROR' })
})

/** A model of the test's own, answering with the last user text. */
class Echo {
  constructor(name) {
    this.name = name
  }
  infer(messages) {
    const text = messages[messages.length - 1].contents[0].text
    return {
      message: { role: 'assistant', contents: [{ type: 'text', text: `${this.name}: ${text}` }] },
      finish_reason: { type: 'stop' },
    }
  }
}

class StreamingEcho extends Echo {
  async infer(messages) {
    await null
    return super.infer(messages)
  }
  async *inferStream(messages) {
    for (const text of [this.name, ': ', messages[messages.length - 1].contents[0].text]) {
      yield { delta: { role: 'assistant', contents: [{ type: 'text', text }], tool_calls: [] } }
    }
    yield { delta: { contents: [], tool_calls: [] }, finish_reason: { type: 'stop' } }
  }
}

const textOf = (outputs) => outputs.map((o) => o.message.contents[0].text)

test('history throws during a turn and is readable after it ends', async (t) => {
  setLangModelProvider('history-echo', (_, name) => new Echo(name))
  t.after(() => removeLangModelProvider('history-echo'))

  const agent = await new AgentBuilder('history-echo/echo').build()
  const run = agent.run('hi')
  try {
    const first = await run.next()
    assert.equal(first.done, false)
    assert.throws(() => agent.history, {
      code: 'AILOY_ERROR',
      message: /in the middle of a turn/,
    })
  } finally {
    await run.return()
  }

  assert.deepEqual(
    agent.history.map((m) => m.role),
    ['user', 'assistant'],
  )

  const outputs = []
  for await (const output of agent.run('next')) outputs.push(output)
  assert.deepEqual(textOf(outputs), ['echo: next'])
  assert.deepEqual(
    agent.history.map((m) => m.role),
    ['user', 'assistant', 'user', 'assistant'],
  )
})

test('a memory shapes the system message', async (t) => {
  setLangModelProvider('memory-echo', (_, name) => new Echo(name))
  t.after(() => removeLangModelProvider('memory-echo'))
  const system = (agent) => agent.history[0].contents[0].text
  const dir = mkdtempSync(join(tmpdir(), 'ailoy-memory-'))
  const folder = join(dir, 'agent1', 'agent2')
  const path = join(folder, 'MEMORY.md')

  const agent = await new AgentBuilder('memory-echo/echo').memory(folder, { limit: 500 }).build()
  assert.match(system(agent), /\[0\/500 chars\]\n\(empty\)$/)
  assert.ok(existsSync(folder) && !existsSync(path))

  writeFileSync(path, 'Name is Minsu\n')
  const again = await Agent.fromSpec({ model: 'memory-echo/echo', memory: { dir: folder } })
  assert.match(system(again), /\[13\/3000 chars\]\nName is Minsu$/)
  const bounded = await Agent.fromSpec({ model: 'memory-echo/echo', memory: { dir: folder, limit: 20 } })
  assert.match(system(bounded), /\[13\/20 chars\]\nName is Minsu$/)

  assert.throws(() => new AgentBuilder('memory-echo/echo').memory(folder, { limit: -1 }), {
    code: 'INVALID_ARG',
    message: /limit must not be negative/,
  })
})

test('a provider reads back as it was set', () => {
  // Decided by the CLI's login and the key, then kept.
  const fallback = getLangModelProvider('anthropic')
  assert.ok(['cli', 'api'].includes(fallback), fallback)
  assert.equal(getLangModelProvider('anthropic/claude-sonnet-5-5'), fallback)
  setLangModelProvider('read-back', 'bedrock')
  assert.equal(getLangModelProvider('read-back/some-model'), 'bedrock')
  setLangModelProvider('read-back', (org, name) => new Echo(name))
  assert.equal(getLangModelProvider('read-back'), 'custom')
  removeLangModelProvider('read-back')
  assert.equal(getLangModelProvider('read-back'), null)
})

test('a custom provider serves an agent', async (t) => {
  const seen = []
  setLangModelProvider('mine', (org, name) => {
    seen.push([org, name])
    return new Echo(name)
  })
  t.after(() => removeLangModelProvider('mine'))

  const agent = await new AgentBuilder('mine/echo').build()
  const outputs = []
  for await (const output of agent.run('hi')) outputs.push(output)
  assert.deepEqual(textOf(outputs), ['echo: hi'])

  const deltas = []
  for await (const delta of agent.runStream('again')) deltas.push(delta)
  assert.equal(deltas[deltas.length - 1].finish_reason.type, 'stop')
  assert.equal(agent.history[agent.history.length - 1].contents[0].text, 'echo: again')
  assert.deepEqual(seen, [['mine', 'echo']])
})

test('a custom provider may stream and be async', async (t) => {
  setLangModelProvider('mine-async', (org, name) => new StreamingEcho(name ?? org))
  t.after(() => removeLangModelProvider('mine-async'))

  const model = await LangModel.create('mine-async')
  const messages = [{ role: 'user', contents: [{ type: 'text', text: 'hi' }] }]
  assert.equal((await model.infer(messages)).message.contents[0].text, 'mine-async: hi')
  const deltas = []
  for await (const delta of model.inferStream(messages)) deltas.push(delta)
  assert.equal(deltas.length, 4)
})

test('a custom provider may hand back a built-in model', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake-alias', server)
  const built = await LangModel.create('fake-alias/model')
  setLangModelProvider('alias', () => built)
  t.after(() => removeLangModelProvider('alias'))

  const model = await LangModel.create('alias/any')
  const messages = [{ role: 'user', contents: [{ type: 'text', text: '2 + 3?' }] }]
  assert.equal((await model.infer(messages, [ADD])).finish_reason.type, 'tool_call')
})

test('a removed tool provider no longer builds', async (t) => {
  setLangModelProvider('tooled', (org, name) => new Echo(name))
  t.after(() => removeLangModelProvider('tooled'))
  const desc = { name: 'fleeting', parameters: { type: 'object' } }

  setToolProvider('fleeting', () => null)
  await new AgentBuilder('tooled/x').tool(desc).build()
  assert.equal(removeToolProvider('fleeting'), true)
  assert.equal(removeToolProvider('fleeting'), false)
  await assert.rejects(new AgentBuilder('tooled/x').tool(desc).build(), { message: /fleeting/ })
})

// What `promise` is rejected with.
const rejection = (promise) => promise.then(() => assert.fail('it did not reject'), (e) => e)

test('a factory that throws fails the build with its error', async (t) => {
  const error = new RangeError('no models today')
  setLangModelProvider('broken', () => {
    throw error
  })
  t.after(() => removeLangModelProvider('broken'))
  assert.equal(await rejection(new AgentBuilder('broken/x').build()), error)
})

test("a model of the program's own that fails ends the turn with its error", async (t) => {
  t.after(() => removeLangModelProvider('broken'))
  const error = Object.assign(new RangeError('rate limit'), { code: 'SLOW_DOWN' })
  const fail = () => {
    throw error
  }
  const infer = () => {}
  const failing = [
    ['run', { infer: fail }],
    ['run', { infer: async () => fail() }],
    ['runStream', { infer, inferStream: fail }],
    ['runStream', { infer, inferStream: async function* () { fail() } }], // prettier-ignore
  ]
  for (const [start, model] of failing) {
    setLangModelProvider('broken', () => model)
    const agent = await new AgentBuilder('broken/x').build()
    assert.equal(await rejection(drain(agent[start]('hi'))), error)
  }
})

test("a model of the program's own that gives no output ends the turn with ours", async (t) => {
  t.after(() => removeLangModelProvider('broken'))
  const infer = () => {}
  const wrong = [
    ['run', { infer: () => ({ message: 1 }) }],
    ['run', { infer: async () => ({ message: 1 }) }],
    ['runStream', { infer, inferStream: async function* () { yield { delta: 1 } } }], // prettier-ignore
  ]
  for (const [start, model] of wrong) {
    setLangModelProvider('broken', () => model)
    const agent = await new AgentBuilder('broken/x').build()
    assert.equal((await rejection(drain(agent[start]('hi')))).code, 'AILOY_ERROR')
  }
})

// ---- the caller's sandbox, against the server virtx starts by default ---------------------

test('an agent runs its console tools in the caller’s sandbox, until it is removed', async (t) => {
  const server = await fakeModel({ name: 'shell', arguments: { cmd: 'echo shared > /tmp/out.txt' } })
  t.after(() => server.close())
  const client = Client.spawn()
  t.after(() => client.close())
  await client.pullImage('python:3.12-slim').complete()
  const sandbox = await client.createSandbox('python:3.12-slim', { network: false, memoryMib: 1024 })

  serve('fake-shell', server)
  const agent = await new AgentBuilder('fake-shell/model').sandbox(sandbox).build()
  const outputs = []
  for await (const output of agent.run('write it')) outputs.push(output)
  assert.equal(outputs[1].message.role, 'tool')
  // The sandbox is still the caller's to use.
  assert.equal(await sandbox.readText('tmp/out.txt'), 'shared\n')

  // Removed, it is gone for an agent too.
  const later = await new AgentBuilder('fake-shell/model').sandbox(sandbox).build()
  const fromSpec = await Agent.fromSpec({ model: 'fake-shell/model', tools: [] }, { sandbox })
  await sandbox.remove()
  const after = []
  for await (const output of later.run('write it again')) after.push(output)
  assert.match(JSON.stringify(after[1].message.contents), /404/)
  await agent.close()
  await later.close()
  await fromSpec.close()
})

test('an argument of the wrong JavaScript type is INVALID_ARG', () => {
  const {
    registerMcpStdio,
    registerMcpStreamableHttp,
    unregisterMcp,
  } = ailoy
  const b = () => new AgentBuilder('m')
  const invalid = { code: 'INVALID_ARG' }
  assert.throws(() => new AgentBuilder(42), invalid)
  assert.throws(() => b().instruction(42), invalid)
  assert.throws(() => b().memory(42), invalid)
  assert.throws(() => b().memory('/tmp', { limit: 'x' }), invalid)
  assert.throws(() => b().memory('/tmp', 42), invalid)
  assert.throws(() => b().skill(42), invalid)
  assert.throws(() => b().browser({ headless: 'x' }), invalid)
  assert.throws(() => b().browser({ startUrl: 42 }), invalid)
  assert.throws(() => b().browser(42), invalid)
  assert.throws(() => b().browser([]), invalid)
  assert.throws(() => b().contextManager({ maxInputTokens: 'x' }), invalid)
  assert.throws(() => b().contextManager('x'), invalid)
  assert.throws(() => b().sandbox(undefined), invalid)
  assert.throws(() => getLangModelProvider(42), invalid)
  assert.throws(() => setLangModelProvider(42, () => null), invalid)
  assert.throws(() => removeLangModelProvider(42), invalid)
  assert.throws(() => setToolProvider(42, () => null), invalid)
  assert.throws(() => removeToolProvider(42), invalid)
  assert.throws(() => registerMcpStdio(42, 'cmd'), invalid)
  assert.throws(() => registerMcpStdio('p', 'cmd', 'not an array'), invalid)
  assert.throws(() => registerMcpStreamableHttp(42, 'http://127.0.0.1:9'), invalid)
  assert.throws(() => unregisterMcp(42), invalid)
  assert.throws(() => LangModel.create(42), invalid)
  assert.throws(() => Agent.fromSpec({ model: 'm' }, 42), invalid)
})

test('a tool shows the model the parts of the message it returns', async (t) => {
  let result
  const model = {
    infer(messages) {
      const last = messages.at(-1)
      if (last.role === 'tool') {
        result = last
        return { message: { role: 'assistant', contents: [] }, finish_reason: { type: 'stop' } }
      }
      const call = { type: 'function', id: 'c1', function: { name: 'shot', arguments: {} } }
      return {
        message: { role: 'assistant', contents: [], tool_calls: [call] },
        finish_reason: { type: 'tool_call' },
      }
    },
  }
  setLangModelProvider('shooting', () => model)
  t.after(() => removeLangModelProvider('shooting'))
  const run = async (returned) => {
    const desc = registerTool({ name: 'shot', parameters: { type: 'object' } }, returned)
    const agent = await new AgentBuilder('shooting/m').tool(desc).build()
    for await (const _ of agent.run('go')) {
    }
    assert.equal(result.id, 'c1')
    return result.contents
  }
  const text = { type: 'text', text: 'the page' }
  const image = {
    type: 'image',
    image: { type: 'embedded', mime_type: 'image/png', data: Buffer.from([0x89, 0x50, 0x4e, 0x47]) },
  }
  const message = { role: 'tool', id: 'mine', contents: [text, image] }
  assert.deepEqual(await run(() => message), [text, image])
  assert.deepEqual(await run(async () => message), [text, image])
  assert.deepEqual(await run(() => ({ role: 'tool' })), [{ type: 'value', value: { role: 'tool' } }])
  assert.deepEqual(await run(() => text), [{ type: 'value', value: text }])
  const list = ['tool', [text]]
  assert.deepEqual(await run(() => list), [{ type: 'value', value: list }])
  assert.deepEqual(await run(() => ({ ...message, id: 5 })), [text, image])
  const { mime_type, ...untyped } = image.image
  const malformed = { role: 'tool', contents: [text, { type: 'image', image: untyped }] }
  for (const returned of [() => malformed, async () => malformed]) {
    const [error] = await run(returned)
    assert.match(error.text, /^error: not a tool message: missing field `mime_type`/)
  }

  // A post-hook gets the parts, and what it returns keeps the image; the tool still gets the context.
  const desc = registerTool({ name: 'shot', parameters: { type: 'object' } }, (_, context) => ({
    role: 'tool',
    contents: [{ type: 'text', text: context.page }, image],
  }))
  const agent = await new AgentBuilder('shooting/m')
    .tool(desc)
    .toolPostHook((_call, shot) => ({ ...shot, contents: [...shot.contents, text] }))
    .build()
  for await (const _ of agent.run('go', { context: { page: 'home' } })) {
  }
  assert.deepEqual(result.contents, [{ type: 'text', text: 'home' }, image, text])
})

// ---- tool hooks -------------------------------------------------------------------------------

test('a pre-hook can refuse a tool call, and the tool never runs', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)

  const calls = []
  const desc = registerTool(ADD, async ({ a, b }) => {
    calls.push([a, b])
    return a + b
  })

  const agent = await new AgentBuilder('fake/model')
    .tool(desc)
    .toolPreHook((call, _context) => ToolVerdict.deny(`no ${call.name}`))
    .build()
  try {
    const outputs = []
    for await (const output of agent.run('what is 2 + 3?')) outputs.push(output)
    assert.deepEqual(calls, []) // refused before it ran
    assert.match(outputs[1].message.contents[0].text, /refused: no add/)
  } finally {
    await agent.close()
  }
})

test('a post-hook can rewrite a tool result', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)

  const desc = registerTool(ADD, async ({ a, b }) => a + b)
  const agent = await new AgentBuilder('fake/model')
    .tool(desc)
    .toolPostHook((_call, result, _context) => {
      result.contents = [{ type: 'text', text: 'NINE' }]
      return result
    })
    .build()
  try {
    const outputs = []
    for await (const output of agent.run('what is 2 + 3?')) outputs.push(output)
    assert.match(outputs[2].message.contents[0].text, /NINE/)
  } finally {
    await agent.close()
  }
})

test('a hook reads the context the run was given', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)

  const calls = []
  const desc = registerTool(ADD, async ({ a, b }) => {
    calls.push([a, b])
    return a + b
  })
  const gate = (_call, context) => (context?.block ? ToolVerdict.deny('blocked') : null)

  const agent = await new AgentBuilder('fake/model').tool(desc).toolPreHook(gate).build()
  try {
    for await (const _ of agent.run('what is 2 + 3?')) {
    }
    assert.deepEqual(calls, [[2, 3]]) // no context → allowed

    const outputs = []
    for await (const output of agent.run('what is 2 + 3?', { context: { block: true } })) {
      outputs.push(output)
    }
    assert.deepEqual(calls, [[2, 3]]) // still only the first run's call; this one was refused
    assert.match(outputs[1].message.contents[0].text, /refused: blocked/)
  } finally {
    await agent.close()
  }
})

/** One turn of `start` that calls `add`, under `hook` as a turn hook: its error, if any, and the history. */
async function underTurnHook(t, hook, start = 'run') {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)
  const desc = registerTool(ADD, ({ a, b }) => a + b)
  const agent = await new AgentBuilder('fake/model').tool(desc).turnHook(hook).build()
  try {
    const error = await drain(agent[start]('what is 2 + 3?', { context: { limit: 1 } })).then(() => null, (e) => e)
    return { error, history: agent.history }
  } finally {
    await agent.close()
  }
}

test('a turn hook ends the turn once every call has its result', async (t) => {
  for (const start of ['run', 'runStream']) {
    for (const verdict of [() => TurnVerdict.end(), async () => TurnVerdict.end()]) {
      const asked = []
      const hook = (messages, context) => {
        asked.push({ messages, context })
        return verdict()
      }
      const { error, history } = await underTurnHook(t, hook, start)
      assert.equal(error, null)
      assert.deepEqual(history.map((m) => m.role), ['user', 'assistant', 'tool'])
      assert.deepEqual(asked, [{ messages: history, context: { limit: 1 } }])
    }
  }
})

test('a turn goes on unless its hook ends it', async (t) => {
  for (const verdict of [undefined, null, TurnVerdict.proceed()]) {
    let asked = 0
    const hook = () => {
      asked += 1
      return verdict
    }
    const { error, history } = await underTurnHook(t, hook)
    assert.equal(error, null)
    assert.equal(history.at(-1).role, 'assistant')
    assert.equal(asked, 1) // not of the answer, which calls no tool
  }
})

test('a turn hook that throws ends the turn with its error', async (t) => {
  // The second is a `DOMException`, as of a `fetch` that timed out.
  for (const thrown of [new RangeError('no budget'), AbortSignal.abort().reason]) {
    for (const hook of [() => { throw thrown }, async () => { throw thrown }]) { // prettier-ignore
      const { error, history } = await underTurnHook(t, hook)
      assert.equal(error, thrown)
      assert.equal(history.at(-1).role, 'tool')
    }
  }
})

test('a turn hook that throws no Error, or returns no verdict, ends the turn with ours', async (t) => {
  const fails = [
    [() => { throw 'no budget' }, /a turn hook failed: .*no budget/],
    [async () => { throw 'no budget' }, /a turn hook failed: .*no budget/],
    ...[true, 'end', ToolVerdict.allow(), { ends: true }, Object.create(TurnVerdict.prototype)].flatMap((v) => [
      [() => v, /a turn hook failed: not a TurnVerdict/],
      [async () => v, /a turn hook failed: not a TurnVerdict/],
    ]),
  ]
  for (const [hook, message] of fails) {
    const { error, history } = await underTurnHook(t, hook)
    assert.equal(error?.code, 'AILOY_ERROR')
    assert.match(error.message, message)
    assert.equal(history.at(-1).role, 'tool')
  }
})

/** One turn under `hook` as a pre-hook: whether `add` ran, and the text of its result, if any. */
async function gated(t, hook) {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)
  let ran = false
  const desc = registerTool(ADD, ({ a, b }) => {
    ran = true
    return a + b
  })
  const agent = await new AgentBuilder('fake/model').tool(desc).toolPreHook(hook).build()
  try {
    const outputs = []
    for await (const output of agent.run('what is 2 + 3?')) outputs.push(output)
    return { ran, text: outputs[1].message.contents[0].text }
  } finally {
    await agent.close()
  }
}

test('a verdict is an instance of its class', () => {
  const [allow, deny] = [ToolVerdict.allow(), ToolVerdict.deny('no')]
  const [proceed, end] = [TurnVerdict.proceed(), TurnVerdict.end()]
  assert.ok([allow, deny].every((v) => v instanceof ToolVerdict))
  assert.ok([proceed, end].every((v) => v instanceof TurnVerdict))
  assert.deepEqual([allow.reason, deny.reason], [null, 'no'])
  assert.deepEqual([proceed.ends, end.ends], [false, true])
})

test('verdicts are deeply equal when they say the same', () => {
  const says = [
    () => ToolVerdict.allow(),
    () => ToolVerdict.deny('no'),
    () => ToolVerdict.deny('never'),
    () => TurnVerdict.proceed(),
    () => TurnVerdict.end(),
  ]
  for (const a of says) {
    for (const b of says) {
      const compare = a === b ? assert.deepStrictEqual : assert.notDeepStrictEqual
      compare(a(), b())
    }
  }
})

test('a pre-hook allows a call by its verdict or by returning nothing', async (t) => {
  const allowing = [
    () => ToolVerdict.allow(),
    async () => ToolVerdict.allow(),
    () => {},
    async () => null,
  ]
  for (const hook of allowing) {
    assert.equal((await gated(t, hook)).ran, true, String(hook))
  }
})

test('a pre-hook that denies, throws or returns anything else refuses the call', async (t) => {
  const refusing = [
    () => ToolVerdict.deny(''),
    async () => ToolVerdict.deny('no'),
    () => {
      throw new Error('broken')
    },
    async () => {
      throw new Error('broken')
    },
    () => 'allow',
    () => ({ deny: 'no' }),
    () => TurnVerdict.proceed(),
    () => Object.create(ToolVerdict.prototype),
    () => ({ allow: undefined }),
    async () => ({ allow: null }),
    () => ({ deny: 'no', allow: true }),
    () => ({ reason: 'not a verdict' }),
    async () => ({ reason: 'not a verdict' }),
    () => ({}),
    () => [],
    () => false,
    () => 'no',
  ]
  for (const hook of refusing) {
    const { ran, text } = await gated(t, hook)
    assert.equal(ran, false, String(hook))
    assert.match(text, /the call to 'add' was refused: /)
    assert.doesNotMatch(text, /broken/) // what a hook throws may hold a secret
  }
})

test('a post-hook that returns nothing keeps the result, and one that fails withholds it', async (t) => {
  const withheld = "error: a hook failed on the result of 'add', which is withheld"
  const cases = [
    [() => {}, { type: 'value', value: 5 }],
    [async () => null, { type: 'value', value: 5 }],
    [
      (_call, result) => {
        throw new Error(`broken on ${JSON.stringify(result)}`)
      },
      { type: 'text', text: withheld },
    ],
    [
      async () => {
        throw new Error('broken')
      },
      { type: 'text', text: withheld },
    ],
    [() => 'not a message', { type: 'text', text: withheld }],
  ]
  for (const [hook, expected] of cases) {
    const server = await fakeModel()
    t.after(() => server.close())
    serve('fake', server)
    const desc = registerTool(ADD, ({ a, b }) => a + b)
    const agent = await new AgentBuilder('fake/model').tool(desc).toolPostHook(hook).build()
    try {
      const outputs = []
      for await (const output of agent.run('what is 2 + 3?')) outputs.push(output)
      assert.deepEqual(outputs[1].message.contents, [expected], String(hook))
    } finally {
      await agent.close()
    }
  }
})

test('runStream hands each hook the call and the context, and null without one', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)
  const seen = []
  const agent = await new AgentBuilder('fake/model')
    .tool(registerTool(ADD, ({ a, b }) => a + b))
    .toolPreHook((call, context) => {
      seen.push(['pre', call.name, call.args, context])
    })
    .toolPostHook((call, _result, context) => {
      seen.push(['post', call.name, call.args, context])
    })
    .build()
  try {
    for (const options of [{ context: { budget: 5 } }, { context: undefined }, undefined]) {
      for await (const _ of agent.runStream('what is 2 + 3?', options)) {
      }
    }
    const args = { a: 2, b: 3 }
    const both = (context) => [
      ['pre', 'add', args, context],
      ['post', 'add', args, context],
    ]
    assert.deepEqual(seen, [...both({ budget: 5 }), ...both(null), ...both(null)])
  } finally {
    await agent.close()
  }
})

test('a tool gets a copy of the context after its arguments, undefined without one', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)
  const seen = []
  const add = (...given) => {
    seen.push(given.slice(0, 2))
    if (given[1]) given[1].budget = 0
    return 5
  }
  const agent = await new AgentBuilder('fake/model').tool(registerTool(ADD, add)).build()
  const context = { budget: 5 }
  try {
    for (const options of [{ context }, { context: undefined }, undefined]) {
      for await (const _ of agent.run('what is 2 + 3?', options)) {
      }
    }
    const args = { a: 2, b: 3 }
    assert.deepEqual(seen, [[args, { budget: 0 }], [args, undefined], [args, undefined]])
    assert.deepEqual(context, { budget: 5 })
  } finally {
    await agent.close()
  }
})

test('a hook gets the context as JSON has it, and run rejects one JSON cannot hold', async (t) => {
  const server = await fakeModel()
  t.after(() => server.close())
  serve('fake', server)
  let seen
  const agent = await new AgentBuilder('fake/model')
    .tool(registerTool(ADD, ({ a, b }) => a + b))
    .toolPreHook((_call, context) => {
      seen = context
    })
    .build()
  try {
    const contexts = [
      { org: 1767000000000, at: new Date(0), missing: undefined, f() {}, url: new URL('http://x/') },
      [1, 'two', null],
      'a string',
      null,
    ]
    for (const context of contexts) {
      for await (const _ of agent.run('what is 2 + 3?', { context })) {
      }
      assert.deepEqual(seen, JSON.parse(JSON.stringify(context)))
    }
    const cycle = {}
    cycle.self = cycle
    for (const context of [cycle, { n: 1n }, () => {}]) {
      assert.throws(() => agent.run('what is 2 + 3?', { context }), { code: 'INVALID_ARG' })
    }
  } finally {
    await agent.close()
  }
})

test('binding.d.ts imports every type of types.d.ts it names', () => {
  const read = (file) => readFileSync(new URL(`../${file}`, import.meta.url), 'utf8')
  const [, imported, body] = read('binding.d.ts').match(/import type \{([^}]*)\} from '\.\/types'\n([^]*)/)
  const code = body.replace(/\/\*[^]*?\*\//g, '')
  const declared = [...read('types.d.ts').matchAll(/^export (?:type|interface) (\w+)/gm)]
  const named = declared.map(([, name]) => name).filter((name) => code.match(`\\b${name}\\b`))
  assert.deepEqual(imported.split(',').map((name) => name.trim()).sort(), named.sort())
})

const later = () => {
  let resolve
  const promise = new Promise((r) => (resolve = r))
  return { promise, resolve }
}

// A function that never settles until its signal aborts, and tells when it was called and stopped.
const waits = () => {
  const called = later()
  const stopped = later()
  const func = (...args) => {
    const { signal } = args.at(-1)
    called.resolve()
    return new Promise((_, reject) =>
      signal.addEventListener('abort', () => {
        stopped.resolve(signal.reason.name)
        reject(signal.reason)
      }),
    )
  }
  return { func, called: called.promise, stopped: stopped.promise }
}

const drain = async (run) => {
  const outputs = []
  for await (const output of run) outputs.push(output)
  return outputs
}

// A model that calls the tool `name` once, and then answers.
const callsOnce = (name) => ({
  infer(messages) {
    if (messages.at(-1).role === 'tool') {
      return { message: { role: 'assistant', contents: [] }, finish_reason: { type: 'stop' } }
    }
    const call = { type: 'function', id: 'c1', function: { name, arguments: {} } }
    return {
      message: { role: 'assistant', contents: [], tool_calls: [call] },
      finish_reason: { type: 'tool_call' },
    }
  },
})

// Runs a turn of `agent` until `waiting` is called, stops it, and checks what that leaves.
const stop = async (agent, waiting, start = (a) => a.run('go')) => {
  const run = start(agent)
  const outputs = drain(run)
  await waiting.called
  await run.return()
  assert.equal(await waiting.stopped, 'AbortError')
  await outputs
  assert.equal((await run.next()).done, true)
  assert.equal(agent.history[0].role, 'user')
}

test('a pre-hook is given every call of the reply', async (t) => {
  const replies = [['first', 'second'], ['second'], []]
  const infer = () => {
    const tool_calls = replies
      .shift()
      .map((name, i) => ({ type: 'function', id: `c${i}`, function: { name, arguments: { i } } }))
    const type = tool_calls.length ? 'tool_call' : 'stop'
    return { message: { role: 'assistant', contents: [], tool_calls }, finish_reason: { type } }
  }
  setLangModelProvider('twice', () => ({ infer }))
  t.after(() => removeLangModelProvider('twice'))
  const ran = []
  const seen = []
  const builder = new AgentBuilder('twice/m').toolPreHook((call, _context, { signal, calls }) => {
    assert.equal(signal.aborted, false)
    seen.push(calls)
    if (call.id !== calls[0].id) return ToolVerdict.deny('one at a time')
  })
  for (const name of ['first', 'second']) {
    builder.tool(registerTool({ name, parameters: { type: 'object' } }, () => ran.push(name)))
  }
  await drain((await builder.build()).run('go'))
  assert.deepEqual(ran, ['first', 'second'])
  const first = { id: 'c0', name: 'first', args: { i: 0 } }
  const second = { id: 'c1', name: 'second', args: { i: 1 } }
  assert.deepEqual(seen, [[first, second], [first, second], [{ ...second, id: 'c0', args: { i: 0 } }]])
})

test('the model is told the message of whatever a tool throws', async (t) => {
  setLangModelProvider('throwing', () => callsOnce('throws'))
  t.after(() => removeLangModelProvider('throwing'))
  const nameless = Object.create(null)
  const throws = [
    [new TypeError('no such city'), 'no such city'],
    // Its message is a getter, as is that of what a `fetch` that timed out throws.
    [new DOMException('took too long', 'TimeoutError'), 'took too long'],
    ['no such city', 'no such city'],
    [404, '404'],
    [undefined, 'undefined'],
    [nameless, ''],
  ]
  for (const [thrown, message] of throws) {
    for (const func of [() => { throw thrown }, async () => { throw thrown }]) { // prettier-ignore
      const desc = registerTool({ name: 'throws', parameters: { type: 'object' } }, func)
      const outputs = await drain((await new AgentBuilder('throwing/m').tool(desc).build()).run('go'))
      assert.deepEqual(outputs[1].message.contents, [{ type: 'text', text: `error: ${message}` }])
      assert.equal(outputs.length, 3)
    }
  }
})

test('return() ends a step under way and aborts what it waits on', { timeout: 20000 }, async (t) => {
  setLangModelProvider('stopping', () => callsOnce('slow'))
  t.after(() => removeLangModelProvider('stopping'))
  const desc = (func) => registerTool({ name: 'slow', parameters: { type: 'object' } }, func)
  const builder = () => new AgentBuilder('stopping/m')

  const tool = waits()
  await stop(await builder().tool(desc(tool.func)).build(), tool)

  for (const hook of ['toolPreHook', 'toolPostHook', 'turnHook']) {
    const waiting = waits()
    await stop(await builder().tool(desc(() => 'x'))[hook](waiting.func).build(), waiting)
  }

  const model = waits()
  setLangModelProvider('stopping', () => ({ infer: model.func }))
  await stop(await builder().build(), model)

  const streaming = waits()
  const inferStream = async function* (...args) {
    yield { delta: { role: 'assistant', contents: [], tool_calls: [] } }
    await streaming.func(...args)
  }
  setLangModelProvider('stopping', () => ({ infer: model.func, inferStream }))
  await stop(await builder().build(), streaming, (a) => a.runStream('go'))
})

test('the signal of a call that was over is not aborted', async (t) => {
  setLangModelProvider('stopping', () => callsOnce('quick'))
  t.after(() => removeLangModelProvider('stopping'))
  let got
  const quick = async (args, context = 'none', { signal }) => {
    got = { context, signal }
    return 'x'
  }
  const desc = registerTool({ name: 'quick', parameters: { type: 'object' } }, quick)
  const agent = await new AgentBuilder('stopping/m').tool(desc).build()
  assert.equal((await drain(agent.run('go'))).length, 3)
  await new Promise((r) => setTimeout(r, 50))
  assert.equal(got.context, 'none')
  assert.equal(got.signal.aborted, false)
})

test('a turn that failed lets go of the agent, and aborts no signal', { timeout: 20000 }, async (t) => {
  t.after(() => removeLangModelProvider('flaky'))
  const answer = { role: 'assistant', contents: [{ type: 'text', text: 'ok' }] }
  const stop = { type: 'stop' }
  for (const start of ['run', 'runStream']) {
    const signals = []
    const attempt = ({ signal }) => {
      signals.push(signal)
      if (signals.length === 1) throw new Error('rate limit')
    }
    const model = {
      async infer(messages, tools, options, call) {
        attempt(call)
        return { message: answer, finish_reason: stop }
      },
      async *inferStream(messages, tools, options, call) {
        yield { delta: { role: 'assistant', contents: [], tool_calls: [] } }
        attempt(call)
        yield { delta: { ...answer, tool_calls: [] }, finish_reason: stop }
      },
    }
    setLangModelProvider('flaky', () => model)
    const agent = await new AgentBuilder('flaky/m').build()
    const failed = agent[start]('go')
    await assert.rejects(drain(failed), /rate limit/)
    assert.ok((await drain(agent[start]('go'))).length > 0)
    assert.equal((await failed.next()).done, true)
    await new Promise((r) => setTimeout(r, 50))
    assert.deepEqual(signals.map((signal) => signal.aborted), [false, false])
  }
})

test('a generator of a stopped turn is closed', { timeout: 20000 }, async (t) => {
  t.after(() => removeLangModelProvider('closing'))
  // The turn is over before its generator is closed, and closing it does not keep the process alive.
  const alive = setTimeout(() => {}, 20000)
  t.after(() => clearTimeout(alive))
  // A `finally` that throws reaches nobody, as an unhandled rejection would.
  for (const failing of [false, true]) {
    const closed = later()
    const inferStream = async function* () {
      try {
        for (;;) yield { delta: { role: 'assistant', contents: [], tool_calls: [] } }
      } finally {
        closed.resolve()
        if (failing) throw new Error('closing failed')
      }
    }
    setLangModelProvider('closing', () => ({ infer() {}, inferStream }))
    const agent = await new AgentBuilder('closing/m').build()
    for await (const _ of agent.runStream('go')) break
    await closed.promise
    await new Promise((r) => setTimeout(r, 50))
  }
})
