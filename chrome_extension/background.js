// Lucky Bite background worker: sends the store page you are looking at to the Lucky Bite server
// running on this computer (python3 demo_app.py -> http://localhost:8000) and returns its answer.
const API = "http://localhost:8000";

async function restrictions() {
  try { return (await chrome.storage.sync.get("lb_r")).lb_r || []; } catch (e) { return []; }
}

async function freshPage(url) {
  // After the store switches products without reloading (Target and Walmart do this), the page's
  // built-in product data can still describe the first product. Re-load the page the way the
  // browser would; if the store refuses, the content script's copy is used instead.
  try {
    const r = await fetch(url, { credentials: "include" });
    if (!r.ok) return null;
    const t = await r.text();
    return t.length > 20000 && !/px-captcha|are you a robot|access denied/i.test(t) ? t : null;
  } catch (e) { return null; }
}

async function check({ url, html, spa }) {
  const r = await restrictions();
  if (spa) html = (await freshPage(url)) || html;
  let res;
  try {
    res = await fetch(`${API}/api/page`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, html, r }),
    });
  } catch (e) {
    return { error: "offline" };
  }
  const data = await res.json();
  if (!res.ok || data.error) return { error: data.error || `server error ${res.status}` };
  return { data, restrictions: r };
}

chrome.runtime.onMessage.addListener((msg, sender, send) => {
  if (msg && msg.type === "check") {
    check(msg).then(send, (e) => send({ error: String((e && e.message) || e) }));
    return true;  // answer asynchronously
  }
  if (msg && msg.type === "ping") {
    fetch(`${API}/api/restrictions`).then((r) => send({ ok: r.ok }), () => send({ ok: false }));
    return true;
  }
});

chrome.runtime.onInstalled.addListener((d) => {
  if (d.reason === "install") chrome.action.openPopup?.().catch(() => {});
});
