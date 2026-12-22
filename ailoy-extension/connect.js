// Opened by an Ailoy web app as connect.html#server=<url>&code=<code>.
const $ = (id) => document.getElementById(id);
const asked = new URLSearchParams(location.hash.slice(1));
const server = asked.get('server') ?? '';
const code = asked.get('code') ?? '';

let origin = server;
try {
  origin = new URL(server).origin;
} catch {
  $('error').hidden = false;
  $('error').textContent = 'The link names no server.';
  $('allow').disabled = true;
}
$('server').textContent = origin;

async function closeTab() {
  const tab = await chrome.tabs.getCurrent();
  if (tab) chrome.tabs.remove(tab.id);
}

$('allow').addEventListener('click', async () => {
  $('allow').disabled = true;
  const result = await chrome.runtime.sendMessage({ type: 'connect', server, code });
  if (result.ok) {
    $('ask').hidden = true;
    $('done').hidden = false;
    setTimeout(closeTab, 1500);
  } else {
    $('error').hidden = false;
    $('error').textContent = result.error;
  }
});

$('cancel').addEventListener('click', closeTab);
