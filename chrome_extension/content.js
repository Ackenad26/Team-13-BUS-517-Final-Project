// Lucky Bite content script: on a store's product page, reads the page and shows the Lucky Bite panel.
(() => {
  const PRODUCT = /target\.com\/p\/|walmart\.com\/ip\/|wholefoodsmarket\.com\/product\/|amazon\.com\/(?:.+\/)?dp\//i;
  const EXT = chrome.runtime.getURL("").replace(/\/$/, "");
  let host, frame, btn, badge, panelReady = false, lastResult = null, lastUrl = null, firstUrl = location.href, open = true, seq = 0;

  function build() {
    if (host) return;
    host = document.createElement("div");
    host.id = "lucky-bite-root";
    const sh = host.attachShadow({ mode: "closed" });
    sh.innerHTML = `
      <style>
        .btn { position: fixed; right: 18px; bottom: 18px; z-index: 2147483647; width: 58px; height: 58px; border-radius: 50%;
          border: 0; padding: 0; cursor: pointer; background: #fff; box-shadow: 0 6px 20px rgba(20,59,41,.35); }
        .btn img { width: 58px; height: 58px; border-radius: 50%; display: block; }
        .badge { position: absolute; top: -6px; right: -6px; min-width: 26px; height: 26px; border-radius: 13px; padding: 0 6px;
          font: 700 13px/26px Poppins, -apple-system, sans-serif; color: #fff; background: #9fb0a7; text-align: center;
          border: 2px solid #fff; box-sizing: border-box; }
        .panel { position: fixed; right: 18px; bottom: 88px; z-index: 2147483647; width: 390px; height: min(720px, calc(100vh - 110px));
          border: 0; border-radius: 22px; box-shadow: 0 16px 48px rgba(20,59,41,.3); background: #fff; }
        .panel.hidden { display: none; }
      </style>
      <iframe class="panel" title="Lucky Bite"></iframe>
      <button class="btn" title="Lucky Bite"><img alt="Lucky Bite"><span class="badge">…</span></button>`;
    frame = sh.querySelector("iframe");
    btn = sh.querySelector("button");
    badge = sh.querySelector(".badge");
    btn.querySelector("img").src = chrome.runtime.getURL("icons/icon128.png");
    frame.src = chrome.runtime.getURL("panel.html");
    btn.onclick = () => { open = !open; frame.classList.toggle("hidden", !open); };
    document.documentElement.appendChild(host);
  }

  function post(msg) { if (panelReady && frame) frame.contentWindow.postMessage(msg, EXT); }

  window.addEventListener("message", (e) => {
    if (e.origin !== EXT || !e.data) return;
    if (e.data.type === "ready") { panelReady = true; post(lastResult || { type: "loading" }); }
    if (e.data.type === "close") { open = false; frame.classList.add("hidden"); }
    if (e.data.type === "recheck") run(true);
  });

  function setBadge(res) {
    const d = res && res.data, p = d && d.candidates && d.candidates[0] && d.candidates[0].product;
    const mp = (p && p.model_predictions) || {}, flags = mp.restriction_flags || {}, r = res && res.restrictions || [];
    const s = mp.status === "ok" ? mp.yuka_score : null;
    const bad = r.some((k) => flags[k] === "not safe"), ok = r.length && r.every((k) => flags[k] === "safe");
    badge.textContent = res.error ? "!" : s != null ? Math.round(s) : "?";
    badge.style.background = res.error ? "#9fb0a7" : r.length ? (bad ? "#c0392b" : ok ? "#1b915c" : "#e69526")
      : s == null ? "#9fb0a7" : s >= 50 ? "#1b915c" : s >= 25 ? "#e69526" : "#c0392b";
  }

  async function run(force) {
    const url = location.href.split("#")[0];
    if (!PRODUCT.test(url)) { if (host) host.style.display = "none"; return; }
    if (!force && url === lastUrl) return;
    lastUrl = url;
    build();
    host.style.display = "";
    badge.textContent = "…"; badge.style.background = "#9fb0a7";
    const mine = ++seq;
    lastResult = { type: "loading" }; post(lastResult);
    await new Promise((r) => setTimeout(r, 1200));         // let the store finish drawing the page
    if (mine !== seq) return;
    const res = await chrome.runtime.sendMessage({
      type: "check", url, html: document.documentElement.outerHTML, spa: url !== firstUrl.split("#")[0],
    }).catch((e) => ({ error: String(e) }));
    if (mine !== seq) return;
    lastResult = { type: "result", ...res };
    setBadge(res);
    post(lastResult);
  }

  chrome.storage.onChanged.addListener((ch) => { if (ch.lb_r && lastUrl) run(true); });
  setInterval(() => run(false), 1000);   // stores change products without reloading the page
  run(false);
})();
