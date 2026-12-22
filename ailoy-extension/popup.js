const $ = (id) => document.getElementById(id);

async function show() {
  const status = await chrome.runtime.sendMessage({ type: 'status' });
  $('off').hidden = status.connected;
  $('on').hidden = !status.connected;
  $('error').hidden = !status.error;
  $('error').textContent = status.error ?? '';
  $('session').textContent = status.session ?? '';
  $('at').textContent = status.server ?? '';
  $('offline').hidden = status.online;
  $('tabs').textContent = `The agent can use ${status.tabs} tab${status.tabs === 1 ? '' : 's'}.`;
  $('hand').disabled = status.handed;
  if (!$('server').value) {
    const { lastServer } = await chrome.storage.local.get('lastServer');
    $('server').value = lastServer ?? '';
  }
}

$('code').addEventListener('input', () => {
  // Crockford's Base32, as the server reads it: O as 0, I and L as 1.
  const code = $('code').value.toUpperCase().replace(/O/g, '0').replace(/[IL]/g, '1');
  $('code').value = code.replace(/[^0-9A-HJKMNP-TV-Z]/g, '').slice(0, 6);
  if ($('code').value.length === 6 && $('server').value) $('connect').click();
});

$('connect').addEventListener('click', async () => {
  $('connect').disabled = true;
  const server = $('server').value.trim();
  const code = $('code').value;
  const result = await chrome.runtime.sendMessage({ type: 'connect', server, code });
  $('connect').disabled = false;
  if (!result.ok) $('code').value = '';
  await show();
  if (!result.ok) {
    $('error').hidden = false;
    $('error').textContent = result.error;
  }
});

$('disconnect').addEventListener('click', async () => {
  await chrome.runtime.sendMessage({ type: 'disconnect' });
  await show();
});

$('hand').addEventListener('click', async () => {
  await chrome.runtime.sendMessage({ type: 'handOver' });
  await show();
});

show();
