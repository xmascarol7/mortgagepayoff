async function fill(box, url, body) {
  const status = box.querySelector('.status');
  status.textContent = 'Reading…';
  try {
    const res = await fetch(url, {method: 'POST', body});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'That did not work.');
    for (const k of ['investments', 'savings'])
      box.querySelector(`input[name$="_${k}"]`).value = data[k].toFixed(2);
    status.textContent = data.rows ? `Read ${data.rows} rows. Check the totals against AJ Bell before saving.` : 'Balance pulled just now.';
  } catch (err) {
    status.textContent = err.message;
  }
}
document.querySelectorAll('fieldset[data-account]').forEach(box => {
  box.querySelector('.pull')?.addEventListener('click', () => fill(box, '/fetch/' + box.dataset.account));
  box.querySelector('.import')?.addEventListener('change', ev => {
    if (!ev.target.files[0]) return;
    const body = new FormData();
    body.append('file', ev.target.files[0]);
    fill(box, '/import/ajbell', body);
  });
});
document.querySelectorAll('form.work').forEach(form => form.addEventListener('submit', () => {
  const button = form.querySelector('.save button');
  button.textContent = 'Working it out…';
  button.disabled = true;
}));
addEventListener('pageshow', ev => { if (ev.persisted) location.reload(); });
