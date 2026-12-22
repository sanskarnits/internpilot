// InternPilot chat UI. No framework; every piece of external text is escaped before rendering.
const $ = (id) => document.getElementById(id);
const state = {
  userId: localStorage.getItem("ip_user_id"),
  conversationId: sessionStorage.getItem("ip_conversation_id"),
  saved: new Set(),
  votes: {},
  busy: false,
};

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function safeUrl(u) {
  try {
    const url = new URL(u);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : "#";
  } catch { return "#"; }
}

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}), "X-User-Id": state.userId };
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, { ...opts, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.json();
}

async function ensureSession() {
  if (!/^[0-9a-f-]{36}$/i.test(state.userId || "")) {
    const res = await fetch("/api/session", { method: "POST" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const r = await res.json();
    state.userId = r.user_id;
    localStorage.setItem("ip_user_id", state.userId);
  }
}

// --- markdown-lite: escape first, then bold, bullets, [#id] citations --------------------
function renderText(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    let line = raw.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\[#(\d+)\]/g, '<a class="cite" href="#job-$1" data-job="$1">#$1</a>');
    const bullet = line.match(/^\s*[-*•]\s+(.*)/);
    if (bullet) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${bullet[1]}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (line.trim()) html += `<p>${line}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function jobCard(j) {
  const matched = new Set(j.matched_skills || []);
  const skills = (j.skills || []).slice(0, 8)
    .map((s) => `<span class="chip ${matched.has(s) ? "good" : ""}">${esc(s)}</span>`).join("");
  const saved = state.saved.has(j.id);
  const vote = state.votes[j.id] || 0;
  return `
    <article class="job" id="job-${j.id}" data-id="${j.id}">
      <div class="title">${esc(j.title)}</div>
      <div class="meta">${esc(j.company)} · ${esc(j.location || "Location not listed")}${j.also_in ? ` <span title="${esc(j.also_in.join(" · "))}">+${j.also_in.length} more</span>` : ""}${j.posted ? " · posted " + esc(j.posted) : ""}</div>
      <div class="badges">
        ${j.level && j.level !== "unknown" ? `<span class="badge">${esc(j.level)}</span>` : ""}
        ${j.is_remote ? `<span class="badge">remote</span>` : ""}
      </div>
      <div class="chips">${skills}</div>
      <div class="actions">
        <a class="button secondary" href="${esc(safeUrl(j.apply_url))}" target="_blank" rel="noopener noreferrer">Apply ↗</a>
        <button class="icon ${saved ? "on" : ""}" data-act="save" title="Save">${saved ? "★ Saved" : "☆ Save"}</button>
        <button class="icon ${vote === 1 ? "on" : ""}" data-act="like" title="More like this">👍</button>
        <button class="icon ${vote === -1 ? "on" : ""}" data-act="dislike" title="Hide and show fewer like this">👎</button>
      </div>
    </article>`;
}

function addUserMessage(text) {
  $("empty")?.remove();
  const el = document.createElement("div");
  el.className = "msg user";
  el.textContent = text;
  $("messages").appendChild(el);
  scrollDown();
}

function addAssistantShell() {
  const el = document.createElement("div");
  el.className = "msg assistant";
  el.innerHTML = `<div class="status"><span class="dot">Thinking…</span></div><div class="text" hidden></div><div class="jobs"></div>`;
  $("messages").appendChild(el);
  scrollDown();
  return el;
}

function describeTool(name, args) {
  const f = [];
  if (args.level && args.level !== "any") f.push(args.level.replace("_", " "));
  if (args.remote_only) f.push("remote");
  if (args.location) f.push(args.location);
  if (args.company) f.push(args.company);
  switch (name) {
    case "search_jobs": return `Searching jobs: “${args.query}”${f.length ? " · " + f.join(" · ") : ""}`;
    case "get_job": return `Reading job #${args.job_id}`;
    case "analyze_fit": return `Checking your fit for #${args.job_id}`;
    case "save_job": return `Saving #${args.job_id}`;
    case "list_saved": return "Looking at your saved jobs";
    case "remember_preference": return `Remembering: ${args.preference}`;
    case "give_feedback": return `Noting your ${args.signal} on #${args.job_id}`;
    default: return name;
  }
}

function scrollDown() { const m = $("messages"); m.scrollTop = m.scrollHeight; }

async function send(text) {
  if (state.busy || !text.trim()) return;
  state.busy = true;
  $("send").disabled = true;
  addUserMessage(text);
  const shell = addAssistantShell();
  const status = shell.querySelector(".status");
  let firstTool = true;

  try {
    await ensureSession();
    let res;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-User-Id": state.userId },
          body: JSON.stringify({ message: text, conversation_id: state.conversationId }),
        });
        if (res.ok && res.body) break;
        if (attempt === 0 && (res.status === 502 || res.status === 503 || res.status === 504)) {
          status.querySelector(".dot").textContent = "Waking up server…";
          await fetch("/healthz").catch(() => {});
          continue;
        }
        throw new Error(`HTTP ${res.status}`);
      } catch (err) {
        if (attempt === 0 && err instanceof TypeError) {
          status.querySelector(".dot").textContent = "Reconnecting…";
          await fetch("/healthz").catch(() => {});
          continue;
        }
        throw err;
      }
    }
    if (!res || !res.ok || !res.body) throw new Error(`HTTP ${res ? res.status : "network"}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "", gotMessage = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        if (!chunk.startsWith("data: ")) continue;
        const ev = JSON.parse(chunk.slice(6));
        if (ev.type === "conversation") {
          state.conversationId = ev.id;
          sessionStorage.setItem("ip_conversation_id", ev.id);
        } else if (ev.type === "tool") {
          if (firstTool) { status.innerHTML = ""; firstTool = false; }
          const line = document.createElement("span");
          line.className = "dot";
          line.textContent = describeTool(ev.name, ev.args || {});
          status.appendChild(line);
          scrollDown();
        } else if (ev.type === "message") {
          gotMessage = true;
          if (firstTool) status.remove();
          const t = shell.querySelector(".text");
          t.hidden = false;
          t.innerHTML = renderText(ev.text);
          if (ev.error) shell.classList.add("error");
          shell.querySelector(".jobs").innerHTML = (ev.jobs || []).map(jobCard).join("");
          scrollDown();
        } else if (ev.type === "done") {
          refreshSidebar();
        }
      }
    }
    if (!gotMessage) throw new Error("connection closed early");
  } catch (e) {
    status.remove();
    const t = shell.querySelector(".text");
    t.hidden = false;
    t.textContent = `Couldn't reach the server (${e.message || "network error"}). Please try again.`;
    shell.classList.add("error");
  } finally {
    state.busy = false;
    $("send").disabled = false;
  }
}

// --- job card actions (event delegation) ---------------------------------------------------
$("messages").addEventListener("click", async (e) => {
  const cite = e.target.closest(".cite");
  if (cite) {
    const card = document.getElementById(`job-${cite.dataset.job}`);
    if (card) {
      e.preventDefault();
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.add("flash");
      setTimeout(() => card.classList.remove("flash"), 1200);
    }
    return;
  }
  const btn = e.target.closest("button[data-act]");
  if (btn) {
    const id = Number(btn.closest(".job").dataset.id);
    try {
      if (btn.dataset.act === "save") {
        if (state.saved.has(id)) { await api(`/api/saved/${id}`, { method: "DELETE" }); state.saved.delete(id); }
        else { await api("/api/saved", { method: "POST", json: { job_id: id } }); state.saved.add(id); }
      } else {
        const signal = btn.dataset.act === "like" ? 1 : -1;
        await api("/api/feedback", { method: "POST", json: { job_id: id, signal } });
        state.votes[id] = signal;
        if (signal === -1) btn.closest(".job").style.opacity = 0.45;
      }
      document.querySelectorAll(`.job[data-id="${id}"]`).forEach((card) => {
        const jobData = card; // re-render buttons only
        jobData.querySelector('[data-act="save"]').className = `icon ${state.saved.has(id) ? "on" : ""}`;
        jobData.querySelector('[data-act="save"]').textContent = state.saved.has(id) ? "★ Saved" : "☆ Save";
        jobData.querySelector('[data-act="like"]').className = `icon ${state.votes[id] === 1 ? "on" : ""}`;
        jobData.querySelector('[data-act="dislike"]').className = `icon ${state.votes[id] === -1 ? "on" : ""}`;
      });
      refreshSidebar();
    } catch (err) { alert(err.message); }
    return;
  }
  const sug = e.target.closest(".suggestion");
  if (sug) send(sug.textContent);
});

// --- sidebar -----------------------------------------------------------------------------------
async function refreshSidebar() {
  try {
    const me = await api("/api/me");
    state.saved = new Set(me.saved);
    if (me.profile) {
      const p = me.profile;
      $("resumeStatus").textContent = [p.degree, p.graduation_year ? `class of ${p.graduation_year}` : ""].filter(Boolean).join(" · ") || "Resume uploaded.";
    }
    $("skills").innerHTML = (me.skills || []).map((s) => `<span class="chip">${esc(s)}</span>`).join("");
    $("memories").innerHTML = me.memories.length
      ? me.memories.map((m) => `<span class="chip">${esc(m.content)}<button title="Forget" data-mem="${m.id}">×</button></span>`).join("")
      : `<span class="muted small">Nothing yet. Tell the assistant e.g. “I only want remote roles”.</span>`;
    const saved = await api("/api/saved");
    $("saved").innerHTML = saved.length
      ? saved.map((j) => `<li><a href="${esc(safeUrl(j.apply_url))}" target="_blank" rel="noopener noreferrer">${esc(j.title)} <span class="company">· ${esc(j.company)}</span></a><button class="link" data-unsave="${j.id}">remove</button></li>`).join("")
      : `<li class="muted small">Save jobs with ☆ to build a shortlist.</li>`;
  } catch (e) { console.warn(e); }
}

$("memories").addEventListener("click", async (e) => {
  const id = e.target.dataset.mem;
  if (id) { await api(`/api/memories/${id}`, { method: "DELETE" }); refreshSidebar(); }
});
$("saved").addEventListener("click", async (e) => {
  const id = e.target.dataset.unsave;
  if (id) { await api(`/api/saved/${id}`, { method: "DELETE" }); state.saved.delete(Number(id)); refreshSidebar(); }
});

$("resumeInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("resumeStatus").textContent = "Reading your resume…";
  const fd = new FormData();
  fd.append("file", file);
  try {
    await api("/api/resume", { method: "POST", body: fd });
    await refreshSidebar();
  } catch (err) {
    $("resumeStatus").textContent = err.message;
  }
  e.target.value = "";
});

$("deleteMe").addEventListener("click", async () => {
  if (!confirm("Delete your resume, chats, saved jobs and preferences?")) return;
  await api("/api/me", { method: "DELETE" });
  localStorage.removeItem("ip_user_id");
  sessionStorage.removeItem("ip_conversation_id");
  location.reload();
});

$("newChat").addEventListener("click", () => {
  sessionStorage.removeItem("ip_conversation_id");
  location.reload();
});

$("togglePanel").addEventListener("click", () => $("panel").classList.toggle("open"));

// --- composer ------------------------------------------------------------------------------------
const input = $("input");
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = input.scrollHeight + "px"; });
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); }
});
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  input.value = ""; input.style.height = "auto";
  send(text);
});

// --- boot ---------------------------------------------------------------------------------------
(async function boot() {
  await ensureSession();
  refreshSidebar();
  fetch("/api/config").then((r) => r.json()).then((c) => { $("llmBanner").hidden = c.llm_ready; });
  fetch("/api/stats").then((r) => r.json()).then((s) => {
    const when = s.last_refresh ? new Date(s.last_refresh).toLocaleString() : "never";
    $("stats").textContent = `${s.active_jobs.toLocaleString()} live jobs · ${s.companies} companies · ${s.early_career_jobs.toLocaleString()} internship/entry-level · refreshed ${when}`;
  });
})();
