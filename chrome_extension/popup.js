// Lucky Bite popup: pick restrictions (shared with the page panel) and see whether the local server is running.
const LABELS = { vegan: "Vegan", vegetarian: "Vegetarian", pescetarian: "Pescetarian", dairy: "Dairy-free",
  gluten: "Gluten-free", soy: "Soy-free", egg: "Egg-free", tree_nut: "Tree-nut-free", peanut: "Peanut-free",
  sesame: "Sesame-free", fish: "Fish-free", shellfish: "Shellfish-free" };
(async () => {
  let chosen = [];
  try { chosen = (await chrome.storage.sync.get("lb_r")).lb_r || []; } catch (e) {}
  const box = document.getElementById("chips");
  for (const [k, v] of Object.entries(LABELS)) {
    const c = document.createElement("span");
    c.className = "chip" + (chosen.includes(k) ? " on" : "");
    c.textContent = v;
    c.onclick = async () => {
      chosen = chosen.includes(k) ? chosen.filter((x) => x !== k) : [...chosen, k];
      c.classList.toggle("on");
      await chrome.storage.sync.set({ lb_r: chosen });
    };
    box.appendChild(c);
  }
  const st = document.getElementById("status");
  const r = await chrome.runtime.sendMessage({ type: "ping" }).catch(() => ({ ok: false }));
  st.className = "status " + (r && r.ok ? "ok" : "off");
  st.innerHTML = r && r.ok ? "✓ Connected to Lucky Bite on this computer."
    : "Lucky Bite isn't running. In the project folder, run <code>python3 demo_app.py</code>.";
})();
