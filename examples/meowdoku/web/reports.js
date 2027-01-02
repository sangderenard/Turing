/* Report content is untrusted text. No HTML execution or rendering work. */
'use strict';
(() => {
  const $ = id => document.getElementById(id);
  let account = false, current = null, selectedId = null, nextOffset = null, listVersion = 0, detailVersion = 0, busy = false;
  const status = value => { $('status').textContent = value; };
  async function call(path, body) {
    const response = await fetch(path, {credentials: 'same-origin', cache: 'no-store',
      ...(body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})});
    // A proxy or gateway error (502/504) answers with an HTML page: report its HTTP status, not a JSON SyntaxError.
    let value;
    try { value = await response.json(); }
    catch { if (response.ok) throw new Error('The server sent an unreadable answer. Refresh and try again.'); value = {}; }
    if (!response.ok) throw new Error(value.error || `Request failed (${response.status})`);
    return value;
  }
  function restoreSharing() {
    if (!current) return;
    $('visibility').value = current.access.visibility;
    $('group').value = current.access.group_id || '';
    $('signoff').checked = false;
    changeScope();
  }
  function changeScope() {
    $('group-label').hidden = $('visibility').value !== 'group';
    $('signoff-label').hidden = $('visibility').value !== 'public';
    if ($('visibility').value !== 'public') $('signoff').checked = false;
  }
  function detailError(message) {
    const note = $('detail-error');
    if (note) note.textContent = message;
    else if (message) status(message);
  }
  function sharingResult(message) {
    const result = $('sharing-result');
    if (result) result.textContent = message;
    else if (message) status(message);
  }
  async function detail(id) {
    const version = ++detailVersion;
    detailError('');
    sharingResult('');
    current = null; $('detail').hidden = true;
    // Keep the selection retryable even if fetching its content fails.
    selectedId = /^[0-9a-f]{32}$/.test(id) ? id : null;
    if (!selectedId) return;
    try {
      const value = await call(account ? `/api/reports/${id}` : `/api/reports/public/${id}`);
      if (version !== detailVersion) return;
      current = value.report;
      $('title').textContent = current.title; $('body').textContent = current.body;
      $('prompts').textContent = current.prompt_history.join('\n\n');
      $('access').textContent = `Access: ${current.access.visibility}`;
      $('steps').replaceChildren(...current.next_steps.map(step => {
        const li = document.createElement('li'); li.textContent = step.text; return li;
      }));
      $('sharing').hidden = true;
      const note = $('sharing-note') || $('status');
      note.textContent = current.can_share ? 'Loading sharing options...' : '';
      $('detail').hidden = false;
      if (!current.can_share) return;
      try {
        const groups = await call('/api/account/groups');
        if (version !== detailVersion) return;
        $('group').replaceChildren(...groups.groups.map(group => {
          const option = document.createElement('option'); option.value = group.id; option.textContent = group.name; return option;
        }));
        restoreSharing();
        $('sharing').hidden = false;
        note.textContent = '';
      } catch {
        if (version === detailVersion)
          note.textContent = 'Sharing options unavailable. Select Refresh to try again.';
      }
    } catch (error) { if (version === detailVersion) detailError('Could not load report: ' + error.message + ' Select Refresh to retry.'); }
  }
  async function listing(offset = 0) {
    const version = ++listVersion, scope = $('scope').value;
    nextOffset = null; $('next').disabled = true; $('list').replaceChildren();
    status('Loading reports...');
    try {
      const path = scope === 'public' ? `/api/reports/public?offset=${offset}` : `/api/reports?scope=${scope}&offset=${offset}`;
      const value = await call(path);
      if (version !== listVersion) return;
      $('list').replaceChildren(...value.reports.map(report => {
        const li = document.createElement('li'), link = document.createElement('a');
        link.href = '#' + report.id; link.textContent = `${report.category}: ${report.title} (${report.access.visibility})`;
        li.append(link); return li;
      }));
      nextOffset = value.next_offset; $('next').disabled = nextOffset === null;
      status(`${value.reports.length} reports on this page.`);
    } catch (error) { if (version === listVersion) status(error.message); }
  }
  $('scope').addEventListener('change', () => {
    // An unchanged fragment would prevent the same report link from firing hashchange.
    if (location.hash) history.replaceState(history.state, '', location.href.split('#')[0]);
    detailError('');
    ++detailVersion; selectedId = null; current = null; $('detail').hidden = true; listing();
  });
  $('refresh').addEventListener('click', () => { listing(); if (selectedId) detail(selectedId); });
  $('next').addEventListener('click', () => { if (nextOffset !== null) listing(nextOffset); });
  $('visibility').addEventListener('change', changeScope);
  $('cancel').addEventListener('click', restoreSharing);
  $('sharing').addEventListener('submit', async event => {
    event.preventDefault(); if ($('sharing').hidden || !current || busy || !current.can_share) return;
    sharingResult('');
    const id = current.id, visibility = $('visibility').value, viewVersion = detailVersion, expected = current.access.revision;
    const sameView = version => detailVersion === version && current && current.id === id;
    if (visibility === 'public' && !$('signoff').checked) return sharingResult('Check the owner sign-off before publishing.');
    if (visibility === 'group' && !$('group').value) return sharingResult('Choose a group you belong to.');
    busy = true; $('save').disabled = true; $('cancel').disabled = true;
    try {
      await call(`/api/reports/${id}/sharing`, {visibility, group_id: visibility === 'group' ? $('group').value : null,
        expected_revision: expected, sign_off: visibility === 'public'});
      // Confirm the fresh record rather than treating a send as proof of state.
      const verified = await call(`/api/reports/${id}`);
      if (verified.report.access.visibility !== visibility || verified.report.access.revision !== expected + 1)
        throw new Error('Sharing changed again before readback');
      if (!sameView(viewVersion)) return;
      const refresh = detail(id);
      const refreshVersion = detailVersion;
      await refresh;
      // A failed detail reload clears current, but the verified save still changed the list.
      if (detailVersion !== refreshVersion || selectedId !== id) return;
      await listing();
      if (sameView(refreshVersion)) sharingResult('Sharing saved and read back.');
    } catch (error) {
      if (sameView(viewVersion)) sharingResult(error.message + ' Refresh before retrying; no automatic write retry.');
    } finally { busy = false; $('save').disabled = false; $('cancel').disabled = false; }
  });
  window.addEventListener('hashchange', () => detail(location.hash.slice(1)));
  (async () => {
    try {
      const who = await call('/api/account/me'); account = Boolean(who.account);
      $('signin-link').hidden = account;
      const identity = await call('/api/whoami');
      $('scope').querySelector('[value="all"]').hidden = identity.role !== 'admin';
    } catch (error) { status(error.message); }
    // "My reports" and "My group spaces" read /api/reports?scope=mine|shared, which needs an account: a signed-out
    // visitor is offered the public list only.
    for (const value of ['mine', 'shared']) {
      const option = $('scope').querySelector(`[value="${value}"]`);
      option.hidden = !account; option.disabled = !account;
    }
    if (!account && $('scope').value !== 'public') $('scope').value = 'public';
    await listing(); if (location.hash) await detail(location.hash.slice(1));
  })();
})();
