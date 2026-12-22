// Connects this Chrome to one Ailoy session. The server sends CDP as a browser's endpoint gets
// it; the agent sees only the tabs of the "Ailoy" group: those it opens and those handed over.

const GROUP = 'Ailoy';
// Close codes after which the session is not reconnected to.
const FINAL = new Set([4000, 4001, 4003, 4029]);

const state = { ws: null, server: null, resume: null, session: null, error: null };
// tabId -> { targetId, created }
let tabs = new Map();
// The client's sessions, each of one tab, and the sessions Chrome attached in a tab for it.
const sessions = new Map();
const children = new Map();
let discover = false;
let retries = 0;

const ready = restore();

async function restore() {
  const { conn, kept } = await chrome.storage.session.get(['conn', 'kept']);
  if (kept) tabs = new Map(kept);
  if (conn) {
    Object.assign(state, conn);
    open(`resume=${encodeURIComponent(conn.resume)}`);
  }
  badge();
}

function save() {
  const conn = state.resume
    ? { server: state.server, resume: state.resume, session: state.session }
    : null;
  chrome.storage.session.set({ conn, kept: [...tabs] });
}

function badge() {
  chrome.action.setBadgeBackgroundColor({ color: '#1a73e8' });
  chrome.action.setBadgeText({ text: state.ws && state.session ? 'ON' : '' });
}

function endpoint(server, query) {
  const url = new URL(server);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.pathname = `${url.pathname.replace(/\/$/, '')}/browser`;
  url.search = query;
  url.hash = '';
  return url.href;
}

// Connect by `query`, a code or the resume token: resolves once attached, or refused.
function open(query) {
  return new Promise((resolve) => {
    let ws;
    try {
      ws = new WebSocket(endpoint(state.server, query));
    } catch (e) {
      resolve({ ok: false, error: e.message });
      return;
    }
    state.ws = ws;
    let attached = false;
    ws.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (message.method === 'Ailoy.attached') {
        attached = true;
        retries = 0;
        Object.assign(state, { ...message.params, error: null });
        resetSessions();
        save();
        badge();
        resolve({ ok: true });
        return;
      }
      handle(message);
    };
    ws.onclose = (event) => {
      if (state.ws !== ws) return;
      state.ws = null;
      badge();
      const why = event.reason || 'The server could not be reached.';
      if (!attached && !state.session) resolve({ ok: false, error: why });
      if (FINAL.has(event.code) || !state.resume) {
        end(why);
      } else {
        const wait = Math.min(30, 2 ** retries++) * 1000;
        setTimeout(reconnect, wait);
      }
    };
  });
}

function reconnect() {
  if (!state.ws && state.resume) open(`resume=${encodeURIComponent(state.resume)}`);
}

// Disconnect: the tabs it opened closed, those handed over given back.
async function end(error = null) {
  const ws = state.ws;
  Object.assign(state, { ws: null, resume: null, session: null, error });
  if (ws) ws.close(1000);
  const ended = [...tabs];
  tabs.clear();
  sessions.clear();
  children.clear();
  discover = false;
  save();
  badge();
  for (const [tabId, tab] of ended) {
    await chrome.debugger.detach({ tabId }).catch(() => {});
    if (tab.created) await chrome.tabs.remove(tabId).catch(() => {});
    else await chrome.tabs.ungroup(tabId).catch(() => {});
  }
}

// The client is new: none of its sessions stays.
function resetSessions() {
  for (const tabId of new Set(sessions.values())) {
    chrome.debugger.detach({ tabId }).catch(() => {});
  }
  sessions.clear();
  children.clear();
  discover = false;
}

function send(message) {
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(message));
}

function emit(method, params, sessionId) {
  send(sessionId ? { method, params, sessionId } : { method, params });
}

async function handle(message) {
  const { id, method, sessionId } = message;
  if (method?.startsWith('Ailoy.')) {
    if (method === 'Ailoy.clientConnected' || method === 'Ailoy.clientDisconnected') {
      resetSessions();
    }
    return;
  }
  if (id === undefined) return;
  try {
    const result = await command(message);
    send({ id, sessionId, result: result ?? {} });
  } catch (e) {
    let error = { code: -32000, message: e?.message ?? String(e) };
    try {
      // chrome.debugger rejects with the CDP error as JSON.
      const parsed = JSON.parse(error.message);
      if (parsed?.message) error = parsed;
    } catch {}
    send({ id, sessionId, error });
  }
}

// A session's command goes to its tab as it comes, so that commands keep their order.
function command({ method, params = {}, sessionId }) {
  if (sessionId) {
    const tabId = sessions.get(sessionId);
    if (tabId !== undefined) return chrome.debugger.sendCommand({ tabId }, method, params);
    const child = children.get(sessionId);
    if (child !== undefined) {
      return chrome.debugger.sendCommand({ tabId: child, sessionId }, method, params);
    }
    return Promise.reject(new Error(`No session with given id: ${sessionId}`));
  }
  return browserCommand(method, params);
}

async function browserCommand(method, params) {
  switch (method) {
    case 'Browser.getVersion':
      return {
        protocolVersion: '1.3',
        product: `Chrome/${navigator.userAgent.match(/Chrome\/([\d.]+)/)?.[1] ?? ''}`,
        revision: '',
        userAgent: navigator.userAgent,
        jsVersion: '',
      };
    case 'Target.setDiscoverTargets':
      discover = !!params.discover;
      if (discover) {
        for (const tabId of tabs.keys()) emit('Target.targetCreated', { targetInfo: await info(tabId) });
      }
      return {};
    case 'Target.getTargets':
      return { targetInfos: await Promise.all([...tabs.keys()].map(info)) };
    case 'Target.getTargetInfo':
      return { targetInfo: await info(tabOf(params.targetId)) };
    case 'Target.attachToTarget':
      return attach(tabOf(params.targetId));
    case 'Target.createTarget': {
      const tab = await chrome.tabs.create({ url: params.url || 'about:blank', active: true });
      await manage(tab.id, true);
      return { targetId: tabs.get(tab.id).targetId };
    }
    case 'Target.closeTarget':
      await chrome.tabs.remove(tabOf(params.targetId));
      return { success: true };
    case 'Target.activateTarget': {
      const tab = await chrome.tabs.update(tabOf(params.targetId), { active: true });
      await chrome.windows.update(tab.windowId, { focused: true });
      return {};
    }
    case 'Target.setAutoAttach':
      return {};
    default:
      throw new Error(`'${method}' wasn't found`);
  }
}

function tabOf(targetId) {
  for (const [tabId, tab] of tabs) if (tab.targetId === targetId) return tabId;
  throw new Error(`No target with given id found: ${targetId}`);
}

async function info(tabId) {
  const tab = await chrome.tabs.get(tabId);
  return {
    targetId: tabs.get(tabId).targetId,
    type: 'page',
    title: tab.title ?? '',
    url: tab.url || tab.pendingUrl || '',
    attached: [...sessions.values()].includes(tabId),
    canAccessOpener: false,
    browserContextId: 'default',
  };
}

async function attach(tabId) {
  for (const [sessionId, of] of sessions) if (of === tabId) return { sessionId };
  await chrome.debugger.attach({ tabId }, '1.3');
  const sessionId = crypto.randomUUID().replaceAll('-', '').toUpperCase();
  sessions.set(sessionId, tabId);
  const targetInfo = await info(tabId);
  emit('Target.attachedToTarget', { sessionId, targetInfo, waitingForDebugger: false });
  return { sessionId };
}

// Let the agent use `tabId`, in the Ailoy group of its window.
async function manage(tabId, created) {
  if (tabs.has(tabId)) {
    // A tab the user hands over stays theirs, whoever opened it.
    if (!created) tabs.get(tabId).created = false;
    save();
    return;
  }
  const targets = await chrome.debugger.getTargets();
  const targetId = targets.find((target) => target.tabId === tabId)?.id ?? `tab-${tabId}`;
  tabs.set(tabId, { targetId, created });
  save();
  const tab = await chrome.tabs.get(tabId);
  const [group] = await chrome.tabGroups.query({ title: GROUP, windowId: tab.windowId });
  if (group) {
    await chrome.tabs.group({ groupId: group.id, tabIds: tabId });
  } else {
    const groupId = await chrome.tabs.group({
      tabIds: tabId,
      createProperties: { windowId: tab.windowId },
    });
    await chrome.tabGroups.update(groupId, { title: GROUP, color: 'blue' });
  }
  if (discover) emit('Target.targetCreated', { targetInfo: await info(tabId) });
}

// The agent no longer uses `tabId`, closed or taken out of the group.
function unmanage(tabId) {
  const tab = tabs.get(tabId);
  if (!tab) return;
  tabs.delete(tabId);
  save();
  for (const [sessionId, of] of sessions) {
    if (of !== tabId) continue;
    sessions.delete(sessionId);
    emit('Target.detachedFromTarget', { sessionId, targetId: tab.targetId });
  }
  for (const [sessionId, of] of children) if (of === tabId) children.delete(sessionId);
  chrome.debugger.detach({ tabId }).catch(() => {});
  if (discover) emit('Target.targetDestroyed', { targetId: tab.targetId });
}

chrome.debugger.onEvent.addListener((source, method, params) => {
  let sessionId = source.sessionId;
  if (!sessionId) {
    for (const [id, of] of sessions) if (of === source.tabId) sessionId = id;
  }
  if (!sessionId) return;
  if (method === 'Target.attachedToTarget') children.set(params.sessionId, source.tabId);
  if (method === 'Target.detachedFromTarget') children.delete(params.sessionId);
  emit(method, params, sessionId);
});

chrome.debugger.onDetach.addListener(async (source, reason) => {
  await ready;
  // The user dismissed Chrome's "started debugging" bar: they want it to stop.
  if (reason === 'canceled_by_user') {
    end();
    return;
  }
  const tab = tabs.get(source.tabId);
  for (const [sessionId, of] of sessions) {
    if (of !== source.tabId) continue;
    sessions.delete(sessionId);
    emit('Target.detachedFromTarget', { sessionId, targetId: tab?.targetId });
  }
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  await ready;
  unmanage(tabId);
});

chrome.tabs.onCreated.addListener(async (tab) => {
  await ready;
  // What an agent's tab opens is the agent's too.
  if (state.session && tabs.has(tab.openerTabId)) await manage(tab.id, true);
});

chrome.tabs.onUpdated.addListener(async (tabId, change) => {
  await ready;
  if (!tabs.has(tabId)) return;
  if ('groupId' in change) {
    // A group just made has no title yet: only one titled otherwise is another's.
    const group = change.groupId === -1 ? null : await chrome.tabGroups.get(change.groupId);
    if (!group || (group.title && group.title !== GROUP)) unmanage(tabId);
    return;
  }
  if (discover && ('title' in change || 'url' in change)) {
    emit('Target.targetInfoChanged', { targetInfo: await info(tabId) });
  }
});

chrome.alarms.create('reconnect', { periodInMinutes: 1 });
chrome.alarms.onAlarm.addListener(async () => {
  await ready;
  reconnect();
});

chrome.runtime.onMessage.addListener((message, sender, answer) => {
  respond(message).then(answer);
  return true;
});

async function respond(message) {
  await ready;
  switch (message.type) {
    case 'status': {
      const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
      return {
        connected: !!state.session,
        online: !!state.ws,
        server: state.server,
        session: state.session,
        error: state.error,
        tabs: tabs.size,
        handed: active ? tabs.has(active.id) : false,
      };
    }
    case 'connect': {
      if (state.session || state.ws) await end();
      try {
        new URL(message.server);
      } catch {
        return { ok: false, error: 'The server is not a URL.' };
      }
      state.server = message.server;
      state.error = null;
      chrome.storage.local.set({ lastServer: message.server });
      return open(`code=${encodeURIComponent(message.code)}`);
    }
    case 'disconnect':
      await end();
      return { ok: true };
    case 'handOver': {
      const [active] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!state.session || !active) return { ok: false };
      await manage(active.id, false);
      return { ok: true };
    }
    default:
      return { ok: false };
  }
}
