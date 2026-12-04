// Lucky Bite panel: draws the answer the content script passes in (same look as the phone app).
const API = "http://localhost:8000";
const LABELS = { vegan: "Vegan", vegetarian: "Vegetarian", pescetarian: "Pescetarian", dairy: "Dairy-free",
  gluten: "Gluten-free", soy: "Soy-free", egg: "Egg-free", tree_nut: "Tree-nut-free", peanut: "Peanut-free",
  sesame: "Sesame-free", fish: "Fish-free", shellfish: "Shellfish-free" };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const color = (s) => s == null ? "#9fb0a7" : s >= 75 ? "#1b915c" : s >= 50 ? "#90c939" : s >= 25 ? "#e69526" : "#c0392b";
const word = (s) => s == null ? "Not available" : s >= 75 ? "Excellent" : s >= 50 ? "Good" : s >= 25 ? "Poor" : "Bad";
let chosen = [], editing = false, last = null;

$("close").onclick = () => parent.postMessage({ type: "close" }, "*");

async function loadChosen() {
  try { chosen = (await chrome.storage.sync.get("lb_r")).lb_r || []; } catch (e) { chosen = []; }
}

function mine() {
  const chips = Object.entries(LABELS).map(([k, v]) => `<span class="chip${chosen.includes(k) ? " on" : ""}" data-r="${k}">${v}</span>`).join("");
  return `<div class="mine">My restrictions: ${chosen.length ? chosen.map((r) => LABELS[r]).join(", ") : "none"} · <a id="edit">${editing ? "Done" : "Edit"}</a>
    ${editing ? `<div class="chips">${chips}</div>` : ""}</div>`;
}

function wireMine() {
  $("edit").onclick = () => { editing = !editing; draw(last); };
  document.querySelectorAll("[data-r]").forEach((c) => c.onclick = async () => {
    const k = c.dataset.r;
    chosen = chosen.includes(k) ? chosen.filter((x) => x !== k) : [...chosen, k];
    c.classList.toggle("on");
    await chrome.storage.sync.set({ lb_r: chosen });   // the page re-checks with the new list
  });
}

function card(p, wanted) {
  const mp = p.model_predictions || {}, ok = mp.status === "ok";
  const hs = ok ? mp.yuka_score : null, flags = ok ? mp.restriction_flags : {}, why = mp.restriction_reasons || {};
  const C = 2 * Math.PI * 50, frac = hs == null ? 0 : hs / 100;
  const verdict = !wanted.length ? "" : wanted.some((r) => flags[r] === "not safe") ? `<div class="verdict bad">✗ Not for you</div>`
    : wanted.every((r) => flags[r] === "safe") ? `<div class="verdict ok">✓ OK for you</div>` : `<div class="verdict unk">? Check the label</div>`;
  const live = mp.live ? `<div class="note live">Not in our database yet: Lucky Bite predicted this from the page.</div>` : "";
  const rows = wanted.map((r) => {
    const v = flags[r], cls = v === "safe" ? "safe" : v === "not safe" ? "bad" : "unk";
    return `<div class="flag"><div>${esc(LABELS[r])}${why[r] ? `<small>${esc(why[r])}</small>` : ""}</div><span class="v ${cls}">${v === "safe" ? "Safe" : v === "not safe" ? "Not safe" : "Check label"}</span></div>`;
  }).join("");
  const alts = ok ? (mp.healthier_alternatives || []) : [];
  const swaps = alts.length ? alts.map((a) => `<div class="swap" data-code="${esc(a.barcode)}" data-name="${esc(a.product_name)}" data-brand="${esc(a.brand || "")}">
      <div class="sc" style="background:${color(a.yuka_score)}">${Math.round(a.yuka_score)}</div>
      <div class="t"><b>${esc(a.product_name)}</b><div class="brand">${esc(a.brand || "")}</div><div class="shop">Finding stores…</div></div></div>`).join("")
    : `<p class="note">No healthier option in the same category yet.</p>`;
  return `
    <div class="prod">${p.image_url ? `<img src="${esc(p.image_url)}" alt="">` : ""}
      <div><div class="name">${esc(p.product_name || "Unknown product")}</div><div class="brand">${esc(p.brand || "")}</div></div></div>
    <div class="ring"><svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="50" fill="none" stroke="#e6f5ec" stroke-width="12"/>
      <circle cx="60" cy="60" r="50" fill="none" stroke="${color(hs)}" stroke-width="12" stroke-linecap="round" stroke-dasharray="${C * frac} ${C}"/></svg>
      <div><b style="color:${color(hs)}">${hs != null ? Math.round(hs) : "?"}</b><small>/100</small></div></div>
    <div class="scorecap">Health score · ${word(hs)}${hs != null && mp.yuka_source === "model" ? " (predicted)" : ""}</div>
    ${verdict}${live}
    ${wanted.length ? `<div class="flags">${rows}</div>` : `<p class="note">Pick your restrictions below to get a safe / not safe answer.</p>`}
    <h2>Healthier swaps</h2>${swaps}
    ${alts.length && wanted.length ? `<p class="note">Same category, higher health score, safe for all your restrictions.</p>` : ""}
    ${p.ingredients && p.ingredients.text ? `<details><summary>Ingredients</summary>${esc(p.ingredients.text)}</details>` : ""}`;
}

function wireSwaps() {
  document.querySelectorAll(".swap").forEach(async (el) => {
    const shop = el.querySelector(".shop");
    try {
      const q = new URLSearchParams({ code: el.dataset.code, name: el.dataset.name, brand: el.dataset.brand });
      const r = await (await fetch(`${API}/api/where?${q}`)).json();
      shop.innerHTML = r.found ? `<a href="${esc(r.found.url)}" target="_blank" rel="noopener">Buy at ${esc(r.found.store)} ↗</a>`
        : r.search.map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.store)} ↗</a>`).join("");
    } catch (e) { shop.innerHTML = ""; }
  });
}

const FOOT = `<p class="disclaimer">Lucky Bite is a heads-up, not a guarantee. With a serious allergy, always read the package.
  <a href="${API}/terms" target="_blank" rel="noopener">Terms of use</a></p>`;

function draw(msg) {
  last = msg;
  if (!msg || msg.type === "loading") {
    $("main").innerHTML = `<div class="loading"><div class="spin"></div>Reading this page…</div>`;
    return;
  }
  if (msg.error === "offline") {
    $("main").innerHTML = `<div class="err"><h1>Lucky Bite isn't running</h1>
      <p>Start it on this computer, then reload the page:</p><p><code>python3 demo_app.py</code></p></div>`;
    return;
  }
  if (msg.error) {
    $("main").innerHTML = `<div class="err"><h1>Something went wrong</h1><p>${esc(msg.error)}</p></div>${mine()}`;
    wireMine();
    return;
  }
  const d = msg.data, c = d.candidates || [];
  if (!c.length) {
    $("main").innerHTML = `<div class="err"><h1>Couldn't read this product</h1><p>This page doesn't show a barcode, ingredients or nutrition facts we can use.</p></div>${mine()}${FOOT}`;
    wireMine();
    return;
  }
  $("main").innerHTML = card(c[0].product, d.restrictions || []) + mine() + FOOT;
  wireMine();
  wireSwaps();
}

window.addEventListener("message", (e) => { if (e.source === parent && e.data && e.data.type) draw(e.data); });
loadChosen().then(() => parent.postMessage({ type: "ready" }, "*"));
chrome.storage.onChanged.addListener((ch) => { if (ch.lb_r) { chosen = ch.lb_r.newValue || []; } });
