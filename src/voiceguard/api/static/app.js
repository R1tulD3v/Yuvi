// VoiceGuard dashboard. Vanilla JS with no build step. All server text is inserted with textContent
// (never innerHTML), so a transcript containing markup cannot run script (XSS-safe by construction).
"use strict";

const state = { key: sessionStorage.getItem("vg-key") || "", offset: 0, limit: 25, policyNames: {} };
const $ = (id) => document.getElementById(id);

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = String(text);
  if (cls) e.className = cls;
  return e;
}

async function api(path) {
  const r = await fetch(path, { headers: { "X-API-Key": state.key } });
  if (r.status === 401 || r.status === 403) throw new Error("Key rejected (" + r.status + ")");
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

function bars(container, entries, total) {
  container.replaceChildren();
  const max = Math.max(1, ...entries.map((e) => e[1]));
  for (const [label, value, title] of entries) {
    const row = el("div", null, "bar-row");
    const l = el("span", label, "bar-label");
    if (title) l.title = title;
    const track = el("div", null, "bar-track");
    const fill = el("div", null, "bar-fill");
    fill.style.width = (100 * value / max).toFixed(1) + "%";
    track.appendChild(fill);
    const v = el("span", value.toLocaleString() + (total ? " (" + (100 * value / total).toFixed(1) + "%)" : ""), "bar-val");
    row.append(l, track, v);
    container.appendChild(row);
  }
}

async function loadStats() {
  const s = await api("/v1/stats");
  state.policyNames = s.policy_names;
  const total = s.calls_audited;
  const viol = s.verdicts.VIOLATION || 0;
  $("k-calls").textContent = total.toLocaleString();
  $("k-rate").textContent = total ? (100 * viol / total).toFixed(1) + "%" : "-";
  $("k-crit").textContent = (s.calls_by_max_severity.critical || 0).toLocaleString();
  $("k-review").textContent = s.review_queue.toLocaleString();
  $("k-dlq").textContent = s.dlq + " / " + s.conflicts;
  bars($("policy-bars"), Object.entries(s.calls_by_policy).map(([p, n]) => [p, n, s.policy_names[p]]), total);
  bars($("tier-bars"), Object.entries(s.violations_by_tier), 0);
  const tb = $("agents").querySelector("tbody");
  tb.replaceChildren();
  for (const a of s.agents) {
    const tr = el("tr");
    tr.append(el("td", a.agent_id), el("td", a.calls.toLocaleString()), el("td", a.violations_per_1k));
    tb.appendChild(tr);
  }
  const sel = $("f-policy");
  if (sel.options.length === 1) {
    for (const [p, name] of Object.entries(s.policy_names)) {
      const o = el("option", p + " - " + name);
      o.value = p;
      sel.appendChild(o);
    }
  }
}

async function loadViolations() {
  const q = new URLSearchParams({ limit: state.limit, offset: state.offset });
  if ($("f-policy").value) q.set("policy_id", $("f-policy").value);
  if ($("f-sev").value) q.set("severity", $("f-sev").value);
  const data = await api("/v1/violations?" + q.toString());
  const tb = $("viol").querySelector("tbody");
  tb.replaceChildren();
  for (const v of data.items) {
    const tr = el("tr");
    const link = el("a", v.call_id);
    link.href = "#";
    link.addEventListener("click", (e) => { e.preventDefault(); showCall(v.call_id); });
    const c = el("td"); c.appendChild(link);
    const pol = el("td", v.policy_id); pol.title = state.policyNames[v.policy_id] || "";
    tr.append(c, pol, el("td", v.severity, "sev-" + v.severity), el("td", v.tier), el("td", v.agent_id), el("td", v.evidence, "evidence"));
    tb.appendChild(tr);
  }
  $("page").textContent = String(state.offset / state.limit + 1);
}

async function showCall(id) {
  const a = await api("/v1/audits/" + encodeURIComponent(id));
  $("detail").hidden = false;
  $("d-id").textContent = a.call_id;
  const pill = $("d-verdict");
  pill.textContent = a.verdict + (a.max_severity ? " / " + a.max_severity : "");
  pill.className = "pill " + a.verdict.toLowerCase();
  $("d-meta").textContent = `agent ${a.agent_id} | ${a.direction} | started ${a.started_at_utc} | policy pack ${a.policy_pack_version}`;
  const flagged = new Map();
  for (const v of a.violations) {
    const list = flagged.get(v.turn_index) || [];
    list.push(v);
    flagged.set(v.turn_index, list);
  }
  const ol = $("d-transcript");
  ol.replaceChildren();
  if (flagged.has(-1)) {
    const li = el("li", null, "turn flagged call-level");
    li.appendChild(el("div", "Call-level: " + flagged.get(-1).map((v) => `${v.policy_id} (${v.evidence})`).join("; "), "why"));
    ol.appendChild(li);
  }
  a.transcript_redacted.forEach((t, i) => {
    const li = el("li", null, "turn " + t.speaker + (flagged.has(i) ? " flagged" : ""));
    li.appendChild(el("span", t.speaker.toUpperCase(), "who"));
    li.appendChild(el("span", t.text, "said"));
    if (t.asr_confidence < 0.7) li.appendChild(el("span", "ASR " + t.asr_confidence, "asr"));
    if (flagged.has(i)) {
      li.appendChild(el("div", flagged.get(i).map((v) => `${v.policy_id} [${v.tier}] ${v.detail || ""}`).join(" | "), "why"));
    }
    ol.appendChild(li);
  });
  $("detail").scrollIntoView({ behavior: "smooth" });
}

async function connect() {
  try {
    await loadStats();
    await loadViolations();
    $("app").hidden = false;
    $("msg").hidden = true;
  } catch (err) {
    $("msg").hidden = false;
    $("msg").textContent = err.message;
  }
}

$("keyform").addEventListener("submit", (e) => {
  e.preventDefault();
  state.key = $("apikey").value.trim();
  sessionStorage.setItem("vg-key", state.key);
  connect();
});
$("f-policy").addEventListener("change", () => { state.offset = 0; loadViolations(); });
$("f-sev").addEventListener("change", () => { state.offset = 0; loadViolations(); });
$("next").addEventListener("click", () => { state.offset += state.limit; loadViolations(); });
$("prev").addEventListener("click", () => { state.offset = Math.max(0, state.offset - state.limit); loadViolations(); });
if (state.key) { $("apikey").value = state.key; connect(); }
