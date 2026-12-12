"use strict";
const $ = (s) => document.querySelector(s);
const GiB = 2 ** 30;
const S = { path: null, data: null, selected: new Set(), autoLayers: true, lastEstimate: null, experiments: [],
            importing: false, watching: new Set(), activeImports: new Set(), exportPath: null };

const esc = (x) => String(x ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const val = (x) => (x && typeof x === "object" ? x.value : x);
const gb = (x) => val(x) == null ? "unknown" : (val(x) / GiB).toFixed(2) + " GiB";
const ev = (e) => `<span class="ev ${esc(e)}">${esc(e)}</span>`;
const lv = (o, fmt = (v) => v) => o ? `${o.value == null ? "unknown" : esc(fmt(o.value))} ${ev(o.evidence)}` : "unknown";
const st = (s) => `<span class="st ${esc(s)}">${esc(s)}</span>`;
const canRun = (capability) => ["supported", "experimental"].includes(capability?.status);
function toast(msg) { const d = document.createElement("div"); d.textContent = msg; $("#toast").appendChild(d); setTimeout(() => d.remove(), 6000); }

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}

// ---------------------------------------------------------------- startup
(async function init() {
  try {
    const hw = await api("/api/hardware");
    $("#hw").innerHTML = `${esc(hw.chip)} · ${gb(hw.memory_bytes)} unified (usable ${gb(hw.usable_bytes)}) · ${gb(hw.free_disk_bytes)} free disk${hw.bandwidth_gbps ? " · " + hw.bandwidth_gbps + " GB/s" : ""}`;
    const m = await api("/api/models");
    $("#models").innerHTML = m.models.map((x) => `<option value="${esc(x.name)}">`).join("");
    S.localModels = m.models;
    renderLocal();
    renderMachine().catch(() => { $("#machine").textContent = ""; });
    renderJobs().catch((e) => toast(e.message));
  } catch (e) { toast(e.message); }
  route();
})();

$("#inspect").onclick = inspect;
$("#path").addEventListener("keydown", (e) => { if (e.key === "Enter") inspect(); });

// ------------------------------------------------------------------ routing
// One view at a time. Any hash naming an element opens the view that contains it.
function route() {
  const byId = document.getElementById?.bind(document);
  if (!byId) return;
  let id = (location.hash || "").slice(1);
  let target = id && byId(id);
  if (!target || target.closest("[hidden]")) target = byId(S.data ? (S.data.ollama_metadata || S.data.gguf_metadata ? "ollamaMetadata" : "overview") : "hub");
  const view = target.closest(".view");
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v === view));
  document.querySelectorAll(".sidebar a.step").forEach((a) => {
    const t = byId(a.hash.slice(1));
    a.classList.toggle("current", Boolean(t) && (t === target || (t.closest(".view") === view && !a.classList.contains("sub"))));
  });
  if (target.tagName === "DETAILS") target.open = true;
  if (target !== view.firstElementChild) target.scrollIntoView?.({ block: "start", behavior: "smooth" });
  else globalThis.scrollTo?.({ top: 0 });
}
function go(hash) {
  if (location.hash !== hash) location.hash = hash;
  route();
}
globalThis.addEventListener?.("hashchange", route);

async function inspect() {
  const p = $("#path").value.trim();
  if (!p || $("#inspect").disabled) return;
  $("#inspectError").hidden = true;
  $("#inspect").disabled = true; $("#inspect").textContent = "Opening…";
  try {
    S.data = await api("/api/inspect", { path: p });
    const pathChanged = S.path !== p;
    S.path = p; localStorage.setItem("ms.path", p);
    $("#currentName").textContent = S.data.model?.name || p;
    $("#currentModel").hidden = false;
    S.selected.clear(); S.autoLayers = true;
    S.experiments = [];
    S.exportPath = null;
    $("#deployOllamaControls").hidden = true;
    $("#exportOut").innerHTML = "";
    $("#expSel").innerHTML = "";
    $("#estimate").innerHTML = "";
    invalidateEstimate();
    $("#empty").hidden = true;
    const gguf = S.data.gguf_metadata;
    const metadata = S.data.ollama_metadata || gguf;
    $("#ollamaMetadata").hidden = !metadata;
    $("#benchMetadataOllama").hidden = Boolean(gguf);
    $("#metadataNote").textContent = gguf
      ? "GGUF files can be inspected here but not pruned. To prune this model, search for its safetensors or MLX version."
      : "Tensor operations require a standalone checkpoint and a compatible adapter.";
    $("#content").hidden = Boolean(metadata);
    $("#nav").style.display = metadata ? "none" : "";
    if (metadata) {
      $("#ollamaModel").textContent = S.data.model.name;
      const fields = gguf ? gguf.fields : [
        ["Architecture", metadata.architecture], ["Format", metadata.format],
        ["Parameters", metadata.parameters], ["Quantization", metadata.quantization],
        ["Context length", metadata.context_length], ["Embedding length", metadata.embedding_length],
        ["Capabilities", metadata.capabilities.join(", ")], ["License", metadata.license],
      ];
      $("#ollamaFields").innerHTML = fields.map(([label, value]) => `<div class="kpi"><div class="k">${esc(label)}</div><div class="v">${esc(value || "Unknown")}</div></div>`).join("");
      $("#ollamaSource").textContent = `Reported by ${metadata.reported_by}`;
      go("#ollamaMetadata");
      return;
    }
    const ollama = S.data.model.source === "ollama";
    const executable = Object.values(S.data.adapter.capabilities).some(canRun);
    $("#ollamaImport").hidden = !ollama;
    const importBlocker = ollama && !S.data.model.import_dir
      ? "The running SnugLLM server predates this interface. Restart the server before importing."
      : S.data.model.import_blocker;
    if (pathChanged && !S.importing) $("#ollamaImportJob").innerHTML = "";
    if (pathChanged || !$("#ollamaOut").value) $("#ollamaOut").value = S.data.model.import_dir || "";
    $("#ollamaImportControls").hidden = Boolean(importBlocker);
    const copyCapability = S.data.model.import_expert_pruning_only ?
      "A verified copy enables experimental expert pruning for this model." :
      "A standalone checkpoint is required for supported pruning operations.";
    $("#ollamaImportHelp").textContent = "This Ollama tag is read-only. " + (importBlocker ? "" :
      `${copyCapability} A new copy needs about ${gb(S.data.architecture.total_bytes)} of disk space.`);
    $("#runOllamaImport").textContent = S.data.model.reusable_import ? "Verify and open existing copy" : "Create checkpoint copy";
    updateImportControls(importBlocker);
    $("#ollamaImportBlocker").hidden = !importBlocker;
    $("#ollamaImportBlocker").textContent = importBlocker || "";
    if (S.autoCopy && S.autoCopy === p) {  // "Copy and prune": start the copy; when it finishes, the planner opens
      S.autoCopy = null;
      if (!importBlocker && !$("#runOllamaImport").disabled) { go("#ollamaImport"); $("#runOllamaImport").onclick(); }
    }
    const calibrationBlocker = S.data.calibration_blocker ||
      (ollama ? "Calibration requires a standalone checkpoint." : "");
    $("#calibrationControls").hidden = Boolean(calibrationBlocker);
    $("#runCalib").disabled = Boolean(calibrationBlocker);
    $("#calibrationBlocker").hidden = !calibrationBlocker;
    $("#calibrationBlocker").textContent = calibrationBlocker;
    for (const id of ["planner", "optimizer", "experiments", "export"]) {
      const visible = executable || (id === "experiments" && !ollama);
      $("#" + id).hidden = !visible;
      $(`#nav a[href="#${id}"]`).hidden = !visible;
    }
    $("#runExp").hidden = !executable;
    renderOverview(); renderLayers(); renderOpps(); renderImportance();
    if (!ollama) refreshExperiments().catch((e) => toast(e.message));
    if (executable) { setupPlanner(); estimate(); }
    go("#overview");
  } catch (e) {
    $("#inspectError").textContent = `Could not open ${p}. ${e.message}`;
    $("#inspectError").hidden = false;
    go("#hub");
  }
  finally { $("#inspect").disabled = false; $("#inspect").textContent = "Open"; }
}

function updateBadge() {
  const n = S.watching.size;
  $("#jobBadge").textContent = n ? `${n} running` : "";
  $("#jobBadge").hidden = !n;
}

// ------------------------------------------------------------------ presets
const PRESETS = { safe: { q: "8" }, balanced: { q: "mixed_4_6" }, smallest: { q: "4", experts: 0.25 } };
function applyPreset(name) {
  const preset = PRESETS[name];
  if (!preset) return;
  const radio = [...document.querySelectorAll("input[name=q]")].find((r) => r.value === preset.q);
  if (radio && !radio.disabled) radio.checked = true;
  $("#exRatio").value = preset.experts && !$("#exRatio").disabled ? preset.experts : 0;
  document.querySelectorAll("#presets button").forEach((b) => b.classList.toggle("on", b.dataset.preset === name));
  estimate();
}
$("#presets").onclick = (e) => { const b = e.target.closest?.("button[data-preset]"); if (b) applyPreset(b.dataset.preset); };

// ------------------------------------------------------------ hugging face
const JOB_LABEL = { analyze: "Importance analysis", experiment: "Experiment", diagnose: "Diagnosis", export: "Export",
  import_ollama: "Ollama import", build_gguf: "GGUF build for Ollama", sweep: "Measured sweep", benchmark_ollama: "Ollama benchmark",
  deploy_ollama: "Ollama install", compare: "Comparison", download_hf: "Hugging Face download", pull_ollama: "Ollama pull" };
const fmtCount = (n) => n == null ? "—" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n);
const GGUF_NOTE = "GGUF can be downloaded and inspected, but not pruned.";
const FORMAT_LABEL = { mlx: "MLX", safetensors: "Safetensors", gguf: "GGUF · inspect only", other: "Other format" };

async function fillSizes(results) {
  const missing = results.filter((r) => !r.size_bytes && r.format !== "gguf").map((r) => r.repo);
  if (!missing.length) return;
  try {
    const { sizes } = await api(`/api/hub/sizes?repos=${encodeURIComponent(missing.join(","))}`);
    for (const [repo, bytes] of Object.entries(sizes)) {
      if (!bytes) continue;
      const tags = document.querySelector(`.hub-row[data-row="${CSS.escape(repo)}"] .hub-tags`);
      tags?.insertAdjacentHTML?.("afterbegin", `<span class="tag size">${gb(bytes)} download</span>`);
    }
  } catch { /* sizes are a convenience; the selected-model panel always shows the exact size */ }
}

function hubRow(r) {
  const [owner, ...rest] = r.repo.split("/");
  const tags = [`<span class="tag fmt-${esc(r.format)}">${esc(FORMAT_LABEL[r.format] || r.format)}</span>`];
  if (r.size_bytes) tags.push(`<span class="tag size">${gb(r.size_bytes)} download</span>`);
  else if (r.format === "gguf") tags.push('<span class="tag">size depends on the file you pick</span>');
  if (r.params) tags.push(`<span class="tag">${(r.params / 1e9).toFixed(1)} B params</span>`);
  if (r.gated) tags.push('<span class="tag warn">gated · login needed</span>');
  const meta = [`${fmtCount(r.downloads)} downloads`, `${fmtCount(r.likes)} likes`, r.updated ? `updated ${esc(r.updated)}` : ""].filter(Boolean).join(" · ");
  return `<div class="hub-row" data-row="${esc(r.repo)}">
    <div class="hub-main"><div class="hub-name"><span class="owner">${esc(owner)}/</span>${esc(rest.join("/"))}</div>
      <div class="hub-tags">${tags.join("")}<span class="hub-meta">${meta}</span></div></div>
    <button data-fit="${esc(r.repo)}">Will it run?</button>
    <button data-repo="${esc(r.repo)}">Select</button></div>`;
}

function ollamaRow(r) {
  const tags = r.capabilities.map((c) => `<span class="tag">${esc(c)}</span>`);
  if (r.sizes.length) tags.push(`<span class="tag">${esc(r.sizes.slice(0, 6).join(" · "))}${r.sizes.length > 6 ? " …" : ""}</span>`);
  const meta = [r.pulls ? `${esc(r.pulls)} pulls` : "", r.tags ? `${r.tags} tags` : "", r.updated ? `updated ${esc(r.updated)}` : ""].filter(Boolean).join(" · ");
  return `<div class="hub-row" data-row="${esc(r.name)}">
    <div class="hub-main"><div class="hub-name">${esc(r.name)}</div>
      ${r.description ? `<div class="small muted hub-desc">${esc(r.description)}</div>` : ""}
      <div class="hub-tags">${tags.join("")}<span class="hub-meta">${meta}</span></div></div>
    <button class="primary" data-fit="${esc(r.name)}">Will it run?</button>
    <button data-repo="${esc(r.name)}">Select</button></div>`;
}

const SOURCE_LABEL = { ollama: "Ollama", huggingface: "Downloaded from Hugging Face", gguf: "GGUF file" };
const READY_LABEL = { ready: "Can prune", copy: "Copies automatically" };
const READY_NOTE = { copy: "Ollama tags are read-only, so a standalone copy is made first, then pruning opens." };
// Only models that can be pruned (directly, or after an automatic copy) are listed; the rest are counted.
function renderLocal() {
  const models = S.localModels || [];
  const gen = S.localGen = (S.localGen || 0) + 1;
  S.localCount = { checked: 0, shown: 0 };
  $("#localSection").hidden = true;
  $("#localHidden").textContent = models.length ? "Checking which local models can be pruned…" : "";
  $("#localModels").innerHTML = models.map((x, i) => `<div class="hub-row" data-local="${i}" hidden>
    <div class="hub-main"><div class="hub-name">${esc(x.name)}</div>
      <div class="hub-tags"><span class="tag">${esc(SOURCE_LABEL[x.source] || "Local")}</span>
        <span class="tag ready-tag"></span></div>
      <div class="small muted ready-reason"></div></div>
    ${x.source === "huggingface" ? `<button data-fit="${esc(x.name)}">Will it run?</button>` : ""}
    <button class="primary" data-open="${esc(x.path)}">Prune</button></div>`).join("");
  models.forEach((x, i) => checkReadiness(x, i, gen));
}
async function checkReadiness(x, i, gen) {
  let r;
  try { r = await api(`/api/models/readiness?path=${encodeURIComponent(x.path)}&name=${encodeURIComponent(x.name)}`); }
  catch (e) { r = { status: "error", reason: e.message }; }
  if (gen !== S.localGen) return;
  const count = S.localCount, total = (S.localModels || []).length;
  count.checked++;
  const usable = r.status === "ready" || r.status === "copy";
  if (usable) count.shown++;
  const row = document.querySelector(`#localModels [data-local="${i}"]`);
  if (usable && row?.querySelector) {
    row.hidden = false;
    const tag = row.querySelector(".ready-tag");
    tag.textContent = READY_LABEL[r.status];
    tag.className = `tag ready-tag ${r.status}`;
    row.querySelector(".ready-reason").textContent = READY_NOTE[r.status] || r.reason || "";
    const button = row.querySelector("button[data-open]");
    button.dataset.copy = r.status === "copy" ? "1" : "";
    button.textContent = r.status === "copy" ? "Copy and prune" : "Prune";
  }
  $("#localSection").hidden = !count.shown;
  const skipped = count.checked - count.shown;
  $("#localHidden").textContent = count.checked < total ? "Checking which local models can be pruned…" :
    skipped ? `${skipped} other local model${skipped === 1 ? " isn't" : "s aren't"} shown because ${skipped === 1 ? "it" : "they"} can't be pruned (GGUF, embedding or unsupported layout).` : "";
}
function openModel(target) {
  $("#path").value = target;
  return inspect();
}
// A path, .gguf file, Ollama tag or downloaded model name opens directly; anything else is a search.
function looksLocal(q) {
  if (/^(\/|~|\.\.?\/)/.test(q) || /\.gguf$/i.test(q)) return true;
  if ((S.localModels || []).some((m) => m.name === q || m.path === q)) return true;
  return /^[\w.-]+(\/[\w.-]+)?:[\w.-]+$/.test(q) && !q.includes(" ");
}

async function hubSearch() {
  const query = $("#hubQuery").value.trim();
  if (!query || $("#hubSearch").disabled) return;
  if (looksLocal(query)) return openModel(query);
  const source = $("#hubSource").value;
  S.hubSource = source;
  $("#hubSearch").disabled = true;
  $("#hubStatus").textContent = source === "ollama" ? "Searching the Ollama library…" : "Searching Hugging Face…";
  $("#hubChoice").hidden = true;
  $("#hubError").hidden = true;
  try {
    const { results } = source === "ollama"
      ? await api(`/api/ollama/search?q=${encodeURIComponent(query)}`)
      : await api(`/api/hub/search?q=${encodeURIComponent(query)}&format=${encodeURIComponent($("#hubFormat").value)}`);
    $("#hubStatus").textContent = results.length ? `${results.length} models` + (source === "ollama" ? "" : ", most downloaded first") :
      "No models matched. Try a shorter name or another format.";
    $("#hubResults").innerHTML = results.map(source === "ollama" ? ollamaRow : hubRow).join("");
    $("#empty").hidden = true;
    if (source !== "ollama") fillSizes(results);
  } catch (e) {
    $("#hubStatus").textContent = "";
    $("#hubResults").innerHTML = "";
    $("#hubError").textContent = e.message;
    $("#hubError").hidden = false;
  } finally { $("#hubSearch").disabled = false; }
}

async function ollamaChoose(model) {
  $("#hubError").hidden = true;
  $("#hubStatus").textContent = `Loading tags for ${model}…`;
  try {
    const { tags } = await api(`/api/ollama/tags?model=${encodeURIComponent(model)}`);
    const pullable = tags.filter((t) => !t.cloud);
    const label = (t) => `${t.tag}${t.size ? " · " + t.size : ""}${t.context ? " · " + t.context + " context" : ""}${t.mlx_hint ? " · MLX" : ""}`;
    $("#hubRepo").textContent = model;
    $("#hubFileLabel").hidden = false;
    $("#hubFile").innerHTML = pullable.map((t) => `<option value="${esc(t.tag)}">${esc(label(t))}</option>`).join("");
    $("#hubFile").value = (pullable.find((t) => t.mlx_hint) || pullable[0] || {}).tag || "";
    $("#hubGo").textContent = "Pull with Ollama and open";
    $("#hubGo").disabled = !pullable.length;
    $("#hubNote").textContent = pullable.length
      ? "Uses your local Ollama. Tags marked MLX can be copied into a checkpoint and pruned; other tags can be inspected and benchmarked."
      : "This model only has cloud tags, which cannot be downloaded.";
    $("#hubGo").onclick = () => ollamaPull($("#hubFile").value);
    $("#hubChoice").hidden = false;
    $("#hubStatus").textContent = "";
    document.querySelectorAll(".hub-row").forEach((row) => row.classList.toggle("active", row.dataset.row === model));
  } catch (e) {
    $("#hubStatus").textContent = "";
    $("#hubChoice").hidden = true;
    $("#hubError").textContent = e.message;
    $("#hubError").hidden = false;
  }
}

async function ollamaPull(tag) {
  const go = $("#hubGo");
  if (!tag) return;
  go.disabled = true;
  const submitted = await startJob("pull_ollama", { tag, approved: true }, async (job) => {
    go.disabled = false;
    if (job.status !== "done" || !job.result?.path) return;
    $("#path").value = job.result.path;
    await inspect();
  }, "#hubJob");
  if (!submitted) go.disabled = false;
}

async function hubChoose(repo) {
  $("#hubError").hidden = true;
  $("#hubStatus").textContent = `Checking ${repo}…`;
  try {
    const p = await api(`/api/hub/preview?repo=${encodeURIComponent(repo)}`);
    const gguf = p.format === "gguf";
    $("#hubRepo").textContent = repo;
    $("#hubFileLabel").hidden = !gguf;
    $("#hubFile").innerHTML = gguf ? p.choices.map((c) => `<option value="${esc(c.name)}"${c.fits ? "" : " disabled"}>${esc(c.name)} · ${gb(c.bytes)}${c.fits ? "" : " (not enough disk)"}</option>`).join("") : "";
    if (gguf) $("#hubFile").value = (p.choices.find((c) => c.fits) || {}).name || "";
    $("#hubGo").textContent = gguf ? "Download and inspect" : `Download ${gb(p.bytes)} and analyse`;
    $("#hubGo").disabled = !gguf && !p.fits;
    const free = `${gb(p.free_bytes)} free disk.`;
    $("#hubNote").textContent = gguf ? `${GGUF_NOTE} ${free}` :
      (p.fits ? "Saves to the Hugging Face cache, then runs inspection and static analysis. " : "Not enough free disk space. ") + free;
    $("#hubGo").onclick = () => hubDownload(repo, gguf ? $("#hubFile").value : null, p.format);
    $("#hubChoice").hidden = false;
    $("#hubStatus").textContent = "";
    document.querySelectorAll(".hub-row").forEach((row) => row.classList.toggle("active", row.dataset.row === repo));
    $("#hubChoice").scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  } catch (e) {
    $("#hubStatus").textContent = "";
    $("#hubChoice").hidden = true;
    $("#hubError").textContent = e.message;
    $("#hubError").hidden = false;
  }
}

async function hubDownload(repo, choice, format) {
  const go = $("#hubGo");
  go.disabled = true;
  const submitted = await startJob("download_hf", { repo, choice, approved: true }, async (job) => {
    go.disabled = false;
    if (job.status !== "done" || !job.result?.path) return;
    $("#path").value = job.result.path;
    await inspect();
    if (format !== "gguf" && S.path === job.result.path && S.data?.architecture) analyze("static");
  }, "#hubJob");
  if (!submitted) go.disabled = false;
}

$("#hubSearch").onclick = hubSearch;
$("#hubQuery").addEventListener("keydown", (e) => { if (e.key === "Enter") hubSearch(); });
$("#hubResults").onclick = (e) => {
  const f = e.target.closest?.("button[data-fit]");
  if (f) return fitCheck(f.dataset.fit);
  const b = e.target.closest?.("button[data-repo]");
  if (!b) return undefined;
  return S.hubSource === "ollama" ? ollamaChoose(b.dataset.repo) : hubChoose(b.dataset.repo);
};
$("#localModels").onclick = (e) => {
  const f = e.target.closest?.("button[data-fit]");
  if (f) return fitCheck(f.dataset.fit);
  const b = e.target.closest?.("button[data-open]");
  if (!b) return undefined;
  const target = b.dataset.open, copy = b.dataset.copy === "1";
  S.autoCopy = copy ? target : null;
  return openModel(target).then(() => {
    if (!copy && S.path === target && !$("#content").hidden) go("#planner");
  });
};
// ------------------------------------------------------------- fit advisor
const TIER = { fast: "Runs on the GPU", split: "Runs on GPU + CPU: slower", cpu: "Runs on the CPU: slower",
  tight: "Only with other apps closed", no: "Does not fit" };
const memGB = (b) => `${(b / 2 ** 30).toFixed(1)} GiB`;
function fitQuery(target) {
  const q = { context: $("#fitContext").value || "4096", ram: $("#fitRam").value, vram: $("#fitVram").value,
    os: $("#fitRam").value ? $("#fitOs").value : "", target };
  return Object.entries(q).filter(([, v]) => v).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
}
function machineText(m) {
  const gpu = m.gpu ? `${m.gpu}${m.vram_bytes ? " " + memGB(m.vram_bytes) : ""}` : "no supported GPU (models run on the CPU)";
  return `${m.os} · ${memGB(m.memory_bytes)} RAM · ${gpu} · about ${memGB(m.ram_budget_bytes)} free for a model`;
}
async function renderMachine() {
  $("#machine").textContent = "This computer: " + machineText(await api("/api/machine"));
}
async function fitCheck(target) {
  S.fitTarget = target;
  $("#fitOut").innerHTML = `<div class="card fit"><p class="small muted">Checking how much memory ${esc(target)} needs…</p></div>`;
  globalThis.scrollTo?.({ top: 0, behavior: "smooth" });
  try {
    renderFit(await api("/api/fit?" + fitQuery(target)));
  } catch (e) {
    $("#fitOut").innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
  }
}
const gauge = (row, m) => {
  const pct = Math.min(100, Math.round((row.total_bytes / (m.ram_budget_bytes || 1)) * 100));
  return `<span class="gauge fit-${row.tier}" role="img" aria-label="${pct}% of the memory available for a model"><i style="width:${pct}%"></i></span>`;
};
const copyLine = (text) => `<div class="cmd"><code>${esc(text)}</code><button class="copy" data-copy="${esc(text)}">Copy</button></div>`;
function renderFit(r) {
  const planned = $("#fitRam").value ? "the computer you described" : "this computer";
  const sorted = [...r.rows].sort((a, b) => a.weights_bytes - b.weights_bytes);
  const row = (row) => `<tr class="${row.label === r.recommended ? "best" : ""}">
      <td>${esc(row.label)}${row.label === r.recommended ? ' <span class="tag ready-tag ready">Recommended</span>' : ""}${row.aliases?.length ? `<div class="small muted">same as ${esc(row.aliases.join(", "))}</div>` : ""}</td>
      <td>${row.exact ? "" : "≈ "}${memGB(row.weights_bytes)}</td><td>≈ ${memGB(row.total_bytes)}${gauge(row, r.machine)}</td>
      <td><span class="tag fit-${row.tier}">${esc(TIER[row.tier])}</span></td></tr>`;
  const fits = sorted.filter((x) => x.tier !== "no"), too = sorted.filter((x) => x.tier === "no");
  const head = `<thead><tr><th>Size / quantization</th><th>Download</th><th>Memory needed</th><th>On ${planned}</th></tr></thead>`;
  const ctx = r.context_known ? `${r.context} tokens of context (${r.kv_type} cache)`
    : r.context_partial ? "context memory estimated for some sizes: their layout could not be read"
    : "context memory estimated: this source does not publish the model layout";
  let next;
  if (!r.recommended) {
    next = `<p><b>Nothing here fits ${planned}.</b> Pick a smaller size, lower the context, or prune the model to fewer experts or layers.</p>`;
  } else {
    const s = r.setup;
    next = `<p><b>Best choice for ${planned}: ${esc(r.recommended)}</b>${r.max_context ? ` · context up to ${r.max_context} tokens fits` : ""}</p>`;
    if (r.tight_alternative) next += `<p class="small">Also possible if you close other apps first: <b>${esc(r.tight_alternative)}</b></p>`;
    if (r.kv_suggested) next += `<p class="small">It fits only with a compressed context cache. Turn that on once, then restart Ollama:</p>${s.env.map(copyLine).join("")}`;
    if (s.run) next += `<p class="small">Run it:</p>${copyLine(s.run)}`;
    else if (r.source === "huggingface") {
      next += `<p class="small">This repository has no GGUF file, so SnugLLM builds one for Ollama${r.local_path ? " from your downloaded copy" : " (it downloads the full model first)"}. The first build also installs llama.cpp and its converter: about 1–2 GB, one time.</p>
        <button class="primary" data-build="${esc(r.target)}" data-quant="${esc(r.recommended)}" data-local="${r.local_path ? "1" : ""}" data-context="${r.context}">Build ${esc(r.recommended)} for Ollama</button>`;
    } else next += `<p class="small">Ollama can't run this directly. Search for a GGUF version of it.</p>`;
    if (s.modelfile) next += `<details class="small"><summary>Keep a ${r.context}-token context permanently</summary><p>Save as <code>Modelfile</code>, then run <code>ollama create my-model -f Modelfile</code>:</p><pre>${esc(s.modelfile)}</pre></details>`;
  }
  $("#fitOut").innerHTML = `<div class="card fit"><div class="eyebrow">Will it run? · ${esc(r.target)}</div>
    <p class="small muted">${esc(machineText(r.machine))}. Memory shown with ${esc(ctx)}; all figures are estimates.</p>
    ${fits.length ? `<table class="fit-table">${head}<tbody>${fits.map(row).join("")}</tbody></table>` : ""}
    ${too.length ? `<details class="small"><summary>${too.length} larger option${too.length > 1 ? "s don't" : " doesn't"} fit (the smallest needs ≈ ${memGB(too[0].total_bytes)})</summary><table class="fit-table">${head}<tbody>${too.map(row).join("")}</tbody></table></details>` : ""}
    ${next}</div>`;
}
async function buildForOllama(repo, quant, local, context) {
  const build = () => startJob("build_gguf", { source: repo, quant, context, approved: true }, (job) => {
    if (job.status !== "done" || !job.result?.gguf) return;
    const run = job.result.ollama ? `ollama run ${job.result.ollama}` : null;
    $("#fitOut").innerHTML = `<div class="card fit"><div class="eyebrow">Ready in Ollama</div>
      <p><b>${esc(repo)}</b> built as ${esc(quant)} (${memGB(job.result.bytes)}).</p>
      <p class="small muted">${esc(quant)} is lossy: the weights are approximated, not identical to the original.</p>
      ${run ? `<p class="small">Run it:</p>${copyLine(run)}` : `<p class="small">GGUF file: <code>${esc(job.result.gguf)}</code></p>`}</div>`;
    toast("Built for Ollama");
  }, "#hubJob");
  if (local) return build();
  return startJob("download_hf", { repo, approved: true }, (job) => job.status === "done" ? build() : undefined, "#hubJob");
}
$("#fitOut").onclick = (e) => {
  const build = e.target.closest?.("button[data-build]");
  if (build) {
    build.disabled = true;
    const d = build.dataset;
    return buildForOllama(d.build, d.quant, d.local === "1", Number(d.context) || null);
  }
  const b = e.target.closest?.("button[data-copy]");
  if (!b) return;
  globalThis.navigator?.clipboard?.writeText(b.dataset.copy).then(() => toast("Copied"), () => toast("Copy failed: select the text instead"));
};
for (const id of ["#fitOs", "#fitRam", "#fitVram", "#fitContext"]) {
  $(id).onchange = () => {
    if ($("#fitRam").value) {
      const kind = { windows: "Windows PC", linux: "Linux PC", mac: "Mac" }[$("#fitOs").value] || "computer like this one";
      $("#machine").textContent = `Planning for a ${kind} with ${$("#fitRam").value} GB RAM` +
        ($("#fitOs").value === "mac" ? "" : $("#fitVram").value ? ` and a ${$("#fitVram").value} GB NVIDIA GPU` : ", no GPU");
    } else renderMachine().catch(() => {});
    return S.fitTarget ? fitCheck(S.fitTarget) : undefined;
  };
}

$("#hubSource").onchange = () => {
  const ollama = $("#hubSource").value === "ollama";
  $("#hubFormat").hidden = ollama;
  $("#hubQuery").placeholder = ollama ? "Search the Ollama library, e.g. qwen3, llama3.2, gemma3" : "Search Hugging Face, or paste a folder path to open it";
  $("#hubResults").innerHTML = ""; $("#hubChoice").hidden = true; $("#hubStatus").textContent = "";
};

// ---------------------------------------------------------------- overview
function renderOverview() {
  const d = S.data, a = d.architecture, m = d.model, b = d.baseline_estimate;
  const reported = m.reported || {};
  const ollama = m.source === "ollama";
  const count = Object.values(d.adapter.capabilities).filter(canRun).length;
  $("#modelTitle").textContent = m.name;
  $("#modelState").textContent = ollama ? "Ollama model · inspection only" :
    count ? "Standalone checkpoint · planning available" : "Standalone checkpoint · inspection only";
  $("#modelGuidance").textContent = ollama ? "Create a checkpoint copy to use compatible transformations." :
    count ? "Choose a transformation in the planner, then measure its effect in an experiment." :
    "Review available operations or compare this checkpoint with another model.";
  const next = $("#nextAction");
  next.href = ollama ? "#ollamaImport" : count ? "#planner" : "#experiments";
  next.textContent = ollama ? "Checkpoint options" : count ? "Open planner" : "Compare checkpoints";
  const paramLabel = reported.parameters ? "Parameters (Ollama)" : m.source === "ollama" ? "Stored tensor elements" : "Parameters";
  const params = typeof reported.parameters === "number" ? (reported.parameters / 1e9).toFixed(3) + " B" : reported.parameters;
  const quant = reported.quantization || (m.source === "ollama" ? "unknown" :
    a.quantization ? `${a.quantization.bits}-bit${a.quantization.group_size ? " g" + a.quantization.group_size : ""}` : "float");
  const kpi = (k, v) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  $("#cards").innerHTML = [
    kpi(paramLabel, params ? esc(params) : (a.total_params / 1e9).toFixed(3) + " B " + ev("theoretical")),
    kpi("Tensor storage", gb(a.total_bytes)), kpi("Architecture", esc(a.kind.join(" · "))),
    kpi("Layers", a.num_layers), kpi("Experts", a.num_experts ? `${a.num_experts} (top-${a.experts_per_token})` : "—"),
    kpi("Quantization", esc(quant)),
    kpi("Adapter", esc(d.adapter.name) + (d.adapter.validated ? " (validated)" : "")),
    kpi("Runtime @8k", gb(b.memory.runtime_bytes) + " " + ev("theoretical")),
    kpi("Estimated runtime fit @8k", b.memory.fits_in_memory.value === null ? "unknown" : (b.memory.fits_in_memory.value ? "yes" : "no")),
    kpi("License", esc(m.license || "unknown")), kpi("Fingerprint", `<code>${esc(m.fingerprint)}</code>`),
  ].join("");
  const notes = [...a.notes, ...d.adapter.limitations];
  if (m.custom_code_files.length) notes.push("Custom code shipped with checkpoint (never executed): " + m.custom_code_files.join(", "));
  $("#notes").innerHTML = notes.map((n) => `<div class="msg info">${esc(n)}</div>`).join("");
}

// ------------------------------------------------------------ architecture
function renderLayers() {
  const a = S.data.architecture, imp = S.data.importance, prot = new Set(S.data.adapter.protected_layers);
  const selectable = canRun(S.data.adapter.capabilities.layers);
  $("#layerSelectionLegend").hidden = !selectable;
  $("#layerHelp").textContent = (selectable ? "Click a layer to toggle it in the plan. " : "") +
    "Bar height shows layer influence when scores are available.";
  const scores = imp && Object.keys(imp.layer_scores || {}).length ? imp.layer_scores : null;
  const vals = scores ? Object.values(scores) : [];
  const mx = vals.length ? Math.max(...vals.filter((v, i) => !prot.has(i))) || 1 : 1;
  $("#layers").classList.toggle("read-only", !selectable);
  $("#layers").innerHTML = a.layers.map((l) => {
    const s = scores ? scores[l.index] : null;
    const h = s == null ? 80 : Math.max(14, Math.min(100, 14 + 86 * (s / mx)));
    const cls = [l.attention, l.mlp === "moe" ? "moe" : "", S.selected.has(l.index) ? "sel" : "",
                 selectable && prot.has(l.index) ? "prot" : ""].join(" ");
    const tip = `layer ${l.index} · ${l.attention} attention · ${l.mlp} MLP · ${(l.bytes / 2 ** 20).toFixed(1)} MB` + (s != null ? ` · influence ${s.toFixed(4)} (${imp.evidence})` : "");
    return `<div class="layer ${cls}" style="height:${h}px" title="${esc(tip)}" data-i="${l.index}">${l.index}</div>`;
  }).join("");
  if (!selectable) return;
  document.querySelectorAll(".layer").forEach((el) => el.onclick = () => {
    const i = +el.dataset.i;
    if (prot.has(i)) return toast(`Layer ${i} is protected (first/last layer).`);
    const g = S.data.adapter.layer_group_size;
    const grp = g > 1 ? Array.from({ length: g }, (_, j) => Math.floor(i / g) * g + j) : [i];
    const on = !S.selected.has(i);
    grp.forEach((x) => on ? S.selected.add(x) : S.selected.delete(x));
    S.autoLayers = false; $("#lyCount").value = S.selected.size; renderLayers(); estimate();
  });
}

// ----------------------------------------------------------- opportunities
function renderOpps() {
  const readOnly = S.data.model.source === "ollama";
  const limitations = S.data.adapter.limitations;
  const rows = S.data.opportunities.filter((o) => o.id !== "storage").map((o) => `<tr>
    <td><b>${esc(o.title)}</b><div class="small muted">${esc(o.category)}</div></td>
    <td>${st(o.status)}<div class="small muted">${limitations.includes(o.status_reason) ? "" : esc(o.status_reason)}</div></td>
    <td class="num">${gb(o.component_bytes)}<div class="small muted">${o.affected_tensors} tensors</div></td>
      <td class="num">${["supported", "experimental"].includes(o.status) ? gb(o.max_savings_bytes) + " " + ev("theoretical") : "—"}</td>
    <td class="small">${o.affects.map(esc).join("<br>") || "—"}</td>
    ${readOnly ? "" : `<td class="small">${canRun(o) ? o.required_validation.map(esc).join("<br>") || "—" : "—"}</td>`}
    <td class="small">${o.risks.map(esc).join("<br>") || "—"}</td></tr>`).join("");
  $("#oppTable").innerHTML = `<tr><th>Operation</th><th>Status</th><th>Component</th><th>Max saving</th><th>Affects</th>${readOnly ? "" : "<th>Required validation</th>"}<th>Risks</th></tr>${rows}`;
}

// -------------------------------------------------------------- importance
function renderImportance() {
  const imp = S.data.importance;
  if (!imp) { $("#impInfo").innerHTML = `<div class="msg info">Run static weight analysis to estimate component importance.</div>`; drawChart(null); return; }
  $("#impInfo").innerHTML = `<div class="msg info">Importance ${ev(imp.evidence)} · profile ${esc(imp.profile?.name || "static")} · ${imp.seconds}s · ${Object.entries(imp.methods).map(([k, v]) => `<b>${esc(k)}</b>: ${esc(v)}`).join(" · ")}</div>` +
    (imp.baseline_calibration_ppl ? `<div class="small">baseline calibration perplexity ${imp.baseline_calibration_ppl.toFixed(2)} ${ev("calibration")}</div>` : "") +
    imp.warnings.map((w) => `<div class="msg warn">${esc(w === "Static weight proxies are low-confidence; run calibration for activation-aware ranking." ? "Static weight proxies are low-confidence estimates of importance." : w)}</div>`).join("");
  drawChart(imp);
}

function drawChart(imp) {
  const c = $("#impChart"), ctx = c.getContext("2d");
  c.width = c.clientWidth * devicePixelRatio; c.height = 160 * devicePixelRatio; ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.clearRect(0, 0, c.width, c.height);
  if (!imp) return;
  let vals, label;
  if (Object.keys(imp.layer_scores || {}).length) { vals = Object.entries(imp.layer_scores).sort((a, b) => a[0] - b[0]).map((x) => x[1]); label = "layer influence (1 − cos)"; }
  else if (Object.keys(imp.expert_scores || {}).length) { const first = Object.values(imp.expert_scores)[0]; vals = [...first].sort((a, b) => b - a); label = "expert scores, first MoE layer (sorted)"; }
  else if (Object.keys(imp.mlp_scores || {}).length) { const first = Object.values(imp.mlp_scores)[0]; vals = [...first].sort((a, b) => b - a); label = "MLP block scores, first layer (sorted)"; }
  else return;
  const w = c.clientWidth, h = 140, mx = Math.max(...vals) || 1, bw = w / vals.length;
  ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--accent");
  vals.forEach((v, i) => { const bh = (v / mx) * (h - 10); ctx.fillRect(i * bw + 1, h - bh, Math.max(bw - 2, 1), bh); });
  ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--muted"); ctx.font = '12px "IBM Plex Mono", ui-monospace, monospace'; ctx.fillText(label, 4, 154);
}

$("#runCalib").onclick = () => analyze("calibration", {
  workload: $("#workload").value, max_tokens: +$("#maxTokens").value, images: $("#images").value.trim() || null,
});
$("#runStatic").onclick = () => analyze("static");
$("#benchMetadataOllama").onclick = $("#benchOllama").onclick = () => {
  if (S.data?.model.source === "ollama") startJob("benchmark_ollama", {tag: S.path}, showJobResult);
};
function analyze(mode, options = {}) {
  const path = S.path;
  return startJob("analyze", { path, mode, ...options }, (job) => {
    if (job.status !== "done" || !job.result || S.path !== path) return;
    S.data.importance = job.result;
    renderLayers(); renderImportance();
    if (!$("#planner").hidden) estimate();
  });
}
function updateImportControls(blocker = S.data.model.import_blocker) {
  const busy = S.importing || S.activeImports.has(S.path);
  $("#runOllamaImport").disabled = busy || Boolean(blocker);
  $("#ollamaOut").disabled = busy || Boolean(blocker);
}

$("#runOllamaImport").onclick = async () => {
  if ($("#runOllamaImport").disabled) return;
  const out = $("#ollamaOut").value.trim();
  if (!out) return toast("Choose a new checkpoint folder.");
  const tag = S.path;
  S.importing = true;
  updateImportControls();
  $("#ollamaImportJob").innerHTML = '<div class="job">Starting checkpoint import…</div>';
  const submitted = await startJob("import_ollama", {tag, out_dir: out}, async (job) => {
    S.importing = false;
    updateImportControls();
    if (job.result && S.path === tag && $("#path").value.trim() === tag && !$("#inspect").disabled) {
      $("#path").value = job.result.path;
      await inspect();
      if (S.path === job.result.path && !$("#planner").hidden) go("#planner");
    }
  }, "#ollamaImportJob");
  if (!submitted) {
    S.importing = false;
    updateImportControls();
  }
};

// ----------------------------------------------------------------- planner
function setupPlanner() {
  const caps = S.data.adapter.capabilities, a = S.data.architecture;
  const en = (id, op) => {
    const capability = caps[op];
    const ok = canRun(capability);
    const control = $(id);
    control.classList.toggle("disabled", !ok);
    control.title = ok ? "" : capability?.reason || "Capability unavailable.";
    control.querySelectorAll("input, select").forEach((input) => { input.disabled = !ok; });
  };
  en("#ctlLayers", "layers"); en("#ctlExperts", "experts"); en("#ctlMlp", "mlp_neurons"); en("#ctlQuant", "quantization");
  en("#ctlHeads", "attention_heads"); en("#ctlVocab", "vocabulary"); en("#ctlHeal", "healing");
  $("#mergeEx").disabled = !S.data.adapter.merge_experts;
  $("#dropMtp").disabled = !canRun(caps.drop_mtp);
  $("#dropMm").disabled = !canRun(caps.drop_multimodal);
  $("#lyCount").max = Math.max(1, Math.floor(a.num_layers / 3)); $("#lyCount").step = S.data.adapter.layer_group_size;
  ["#lyCount", "#exRatio", "#mlRatio", "#gs", "#dropMtp", "#dropMm", "#ctx", "#hdRatio", "#mergeEx", "#vocabCorpus", "#heal", "#allowTextOnly"].forEach((s) => $(s).oninput = () => { if (s === "#lyCount") S.autoLayers = true; estimate(); });
  document.querySelectorAll("input[name=q]").forEach((r) => r.onchange = estimate);
  $('input[name=q][value=""]').checked = true;
  document.querySelectorAll("#presets button").forEach((b) => b.classList.remove("on"));
  ["#lyCount", "#exRatio", "#mlRatio", "#hdRatio", "#heal"].forEach((s) => $(s).value = 0);
  $("#vocabCorpus").value = "";
  ["#mergeEx", "#allowTextOnly", "#dropMtp", "#dropMm"].forEach((s) => $(s).checked = false);
  $("#optTextOnly").checked = false;
  $("#allowTextOnly").oninput = () => {
    $("#optTextOnly").checked = $("#allowTextOnly").checked;
    estimate();
  };
  $("#optTextOnly").oninput = () => {
    $("#allowTextOnly").checked = $("#optTextOnly").checked;
    estimate();
  };
}

function currentPlan() {
  const q = document.querySelector("input[name=q]:checked").value;
  return {
    remove_layers: S.autoLayers ? [] : [...S.selected].sort((a, b) => a - b),
    expert_prune_ratio: +$("#exRatio").value, mlp_prune_ratio: +$("#mlRatio").value,
    quant_bits: q.startsWith("mixed") ? +q.split("_")[1] : (q ? +q : null), quant_recipe: q.startsWith("mixed") ? q : null,
    quant_group_size: +$("#gs").value,
    drop_mtp: $("#dropMtp").checked, drop_multimodal: $("#dropMm").checked, context_length: +$("#ctx").value,
    attn_group_prune_ratio: +$("#hdRatio").value, merge_experts: $("#mergeEx").checked,
    vocab_corpus: $("#vocabCorpus").value.trim() || null, heal_steps: +$("#heal").value,
    allow_text_only_multimodal: $("#allowTextOnly").checked,
  };
}

let estTimer = null;
let estimateVersion = 0;
function invalidateEstimate() {
  clearTimeout(estTimer);
  S.lastEstimate = null;
  $("#runExp").disabled = true;
  $("#planNext").hidden = true;
  $("#planReadiness").textContent = "Checking plan…";
  return ++estimateVersion;
}
function estimate() {
  const version = invalidateEstimate();
  estTimer = setTimeout(() => doEstimate(version), 150);
}
async function doEstimate(version) {
  if (!S.path || version !== estimateVersion) return;
  $("#exVal").textContent = Math.round($("#exRatio").value * 100) + "%";
  $("#mlVal").textContent = Math.round($("#mlRatio").value * 100) + "%";
  $("#hdVal").textContent = Math.round($("#hdRatio").value * 100) + "%";
  $("#healVal").textContent = $("#heal").value;
  try {
    const r = await api("/api/estimate", { path: S.path, plan: currentPlan(), layer_count: S.autoLayers ? +$("#lyCount").value : null });
    if (version !== estimateVersion) return;
    S.lastEstimate = r;
    if (S.autoLayers) { S.selected = new Set(r.plan.remove_layers); renderLayers(); }
    $("#lyVal").textContent = r.plan.remove_layers.length;
    $("#lyList").innerHTML = r.plan.remove_layers.length ? `${esc(r.plan.remove_layers.join(", "))} ${ev(r.layer_selection_basis || "user")}` : "none";
    renderEstimate(r, "#estimate");
  } catch (e) {
    if (version === estimateVersion) {
      $("#estimate").innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
      $("#planReadiness").textContent = "The plan could not be evaluated.";
    }
  }
}

function renderEstimate(r, target) {
  const e = r.estimate, s = e.sizes, m = e.memory, sp = e.speed, c = r.compat;
  const kpi = (k, v) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  $(target).innerHTML = `<h3>${esc(r.plan.name)}</h3><div class="big">
    ${kpi("Checkpoint", `${gb(s.original_checkpoint_bytes)} → ${gb(s.final_checkpoint_bytes)} ${ev("theoretical")}`)}
    ${kpi("Savings", `${s.savings_pct.value}% ${ev("theoretical")}`)}
    ${kpi("Parameters", `${(s.final_params.value / 1e9).toFixed(3)} B ${ev("theoretical")}`)}
    ${kpi("Runtime memory", `${gb(m.runtime_bytes)} ${m.fits_in_memory.value === false ? "(does not fit)" : m.fits_in_memory.value ? "(fits)" : ""}`)}
    ${kpi("KV cache", gb(m.kv_cache_bytes))}
    ${kpi("Decode upper bound", sp.decode_tps_upper_bound.value ? `${sp.original_decode_tps_upper_bound.value} → ${sp.decode_tps_upper_bound.value} tok/s ${ev("theoretical")}` : "unknown")}
    ${kpi("Quality risk", `<span class="risk ${esc(e.risk_class)}">${esc(e.risk_class)}</span> <span class="small muted">confidence ${esc(e.risk_confidence)}</span>`)}
    </div>
    <table class="tbl small"><tr><th>Memory figure</th><th>Value</th><th>Note</th></tr>
    ${Object.entries(m).filter(([k]) => k.endsWith("bytes")).map(([k, v]) => `<tr><td>${esc(k.replace(/_/g, " "))}</td><td>${gb(v)} ${ev(v.evidence)}</td><td class="muted">${esc(v.note)}</td></tr>`).join("")}</table>
    <p class="small"><b>Execution order</b> (compatibility graph): ${esc(c.order.join(" → ") || "—")}</p>
    ${e.risk_items.map((i) => `<div class="small"><b>${esc(i.operation)}</b> <span class="risk ${esc(i.risk_class)}">${esc(i.risk_class)}</span> ${ev(i.evidence)} ${esc(i.rationale)}</div>`).join("")}
    ${[...c.warnings, ...e.warnings].map((w) => `<div class="msg warn">${esc(w)}</div>`).join("")}
    ${[...c.errors, ...e.errors].map((w) => `<div class="msg err">${esc(w)}</div>`).join("")}
    <p class="small muted">Risk is a heuristic class, not a measured quality loss. Run an experiment to measure.</p>`;
  const blocker = c.errors[0] || e.errors[0] || (!c.order.length ? "Choose a transformation to run an experiment." : "");
  $("#runExp").disabled = Boolean(blocker);
  $("#planNext").hidden = Boolean(blocker);
  $("#planReadiness").textContent = blocker || "Plan ready for an experiment.";
}

// --------------------------------------------------------------- optimizer
function searchOptions() {
  const pol = { ...policy(), max_risk_class: $("#maxRisk").value };
  if ($("#budget").value) pol.max_runtime_memory_gb = +$("#budget").value;
  return {path: S.path, policy: pol, goal: $("#goal").value, context_length: +$("#ctx").value,
          allow_experimental: $("#allowExp").checked, allow_text_only_multimodal: $("#optTextOnly").checked,
          allow_drop_mtp: $("#optDropMtp").checked};
}

$("#runSweep").onclick = () => startJob("sweep", {
  ...searchOptions(), max_candidates: +$("#sweepCandidates").value, max_minutes: +$("#sweepMinutes").value,
}, showJobResult);

$("#runOpt").onclick = async () => {
  $("#runOpt").disabled = true; $("#optOut").innerHTML = "Searching…";
  try {
    const options = searchOptions();
    const r = await api("/api/optimize", options);
    if (S.path !== options.path) return;
    const row = (x, i, rec) => `<tr><td><b>${esc(x.plan.name)}</b>${rec && i === 0 ? ' <span class="tag ready-tag ready">Best</span>' : ""}${x.why ? `<div class="small muted">${esc(x.why)}</div>` : ""}</td>
      <td class="num">${gb(x.estimate.sizes.final_checkpoint_bytes)}</td><td class="num">${x.estimate.sizes.savings_pct.value}%</td>
      <td class="num">${gb(x.estimate.memory.runtime_bytes)}</td><td><span class="risk ${esc(x.estimate.risk_class)}">${esc(x.estimate.risk_class)}</span></td>
      <td><button data-plan='${esc(JSON.stringify(x.plan))}' class="use">Use this plan</button></td></tr>`;
    $("#optOut").innerHTML = `<p class="small">Evaluated ${r.evaluated} candidates ${ev("theoretical")} · rejected: ${esc(JSON.stringify(r.rejected))}</p>
      ${r.reason ? `<div class="msg warn">${esc(r.reason)}</div>` : ""}
      <h3>Recommendations</h3><table class="tbl"><tr><th>Plan</th><th>Checkpoint</th><th>Savings</th><th>Runtime</th><th>Risk</th><th></th></tr>${r.recommendations.map((x, i) => row(x, i, true)).join("")}</table>
      <details><summary>Theoretical Pareto frontier (${r.pareto.length} plans)</summary><table class="tbl"><tr><th>Plan</th><th>Checkpoint</th><th>Savings</th><th>Runtime</th><th>Risk</th><th></th></tr>${r.pareto.map((x, i) => row(x, i, false)).join("")}</table></details>`;
    document.querySelectorAll(".use").forEach((b) => b.onclick = () => applyPlan(JSON.parse(b.dataset.plan)));
  } catch (e) { $("#optOut").innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
  finally { $("#runOpt").disabled = false; }
};

function applyPlan(p) {
  S.selected = new Set(p.remove_layers); S.autoLayers = false;
  $("#lyCount").value = p.remove_layers.length; $("#exRatio").value = p.expert_prune_ratio; $("#mlRatio").value = p.mlp_prune_ratio;
  document.querySelector(`input[name=q][value="${p.quant_recipe || p.quant_bits || ""}"]`).checked = true;
  $("#gs").value = p.quant_group_size; $("#dropMtp").checked = p.drop_mtp; $("#dropMm").checked = p.drop_multimodal;
  $("#hdRatio").value = p.attn_group_prune_ratio || 0; $("#mergeEx").checked = !!p.merge_experts;
  $("#allowTextOnly").checked = !!p.allow_text_only_multimodal;
  $("#optTextOnly").checked = $("#allowTextOnly").checked;
  if (p.context_length) $("#ctx").value = p.context_length;
  $("#vocabCorpus").value = p.vocab_corpus || ""; $("#heal").value = p.heal_steps || 0;
  renderLayers(); estimate(); go("#planner");
}

// ------------------------------------------------------------- experiments
function policy() {
  const n = (id) => $(id).value === "" ? null : +$(id).value;
  return {
    workload: $("#policyWorkload").value || "general", max_ppl_increase_pct: n("#pPpl"), max_category_ppl_increase_pct: n("#pWorst"), max_kl: n("#pKl"),
    min_top1_agreement: n("#pTop1"), min_probe_pass_ratio: n("#pProbe"), max_checkpoint_gb: n("#pSize"), min_decode_tps: n("#pTps"),
    max_experiment_minutes: n("#pMin"),
    holdout_dir: $("#pHoldout").value.trim() || null, holdout_max_tokens: n("#pHoldoutTokens") ?? 512,
    min_holdout_texts: n("#pHoldoutTexts") ?? 5, min_holdout_probes: n("#pHoldoutProbes") ?? 3,
  };
}

$("#runExp").onclick = () => {
  if (!S.lastEstimate) return;
  startJob("experiment", { path: S.path, plan: S.lastEstimate.plan, policy: policy(), keep: $("#keepArt").checked }, refreshExperiments);
};

$("#runCompare").onclick = () => {
  const modified = $("#comparePath").value.trim();
  if (!modified) return toast("Choose the modified checkpoint directory.");
  startJob("compare", {path: S.path, modified_path: modified, policy: policy(),
                       context_length: +$("#compareContext").value}, showJobResult);
};

async function startJob(type, args, onDone, where) {
  try {
    const { id } = await api("/api/jobs", { type, args });
    if (!where) go(type === "analyze" ? "#analysis" : "#jobCenter");
    if (where) $(where).innerHTML = "";
    watchJob(id, type, onDone, where || (type === "analyze" ? "#impInfo" : "#jobs"));
    return true;
  } catch (e) {
    if (where) $(where).innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
    else toast(e.message);
    return false;
  }
}

function watchJob(id, type, onDone, where = "#jobs") {
  if (S.watching.has(id)) return;
  S.watching.add(id);
  updateBadge();
  const el = document.createElement("div"); el.className = "job"; $(where).prepend(el);
  if (where === "#jobs") $("#jobCenter").hidden = false;
  const isImport = type === "import_ollama";
  const label = isImport ? "Checkpoint import" : JOB_LABEL[type] || type;
  let failures = 0;
  const tick = async () => {
    let j;
    try {
      j = await api("/api/jobs/" + id);
      failures = 0;
    } catch (e) {
      el.innerHTML = `<div class="msg err">Could not read ${esc(label)} status. ${esc(e.message)}</div>`;
      if (++failures < 3) setTimeout(tick, 1000);
      else {
        const retry = document.createElement("button");
        retry.textContent = "Check job status";
        retry.onclick = () => { failures = 0; retry.disabled = true; tick(); };
        el.appendChild(retry);
      }
      return;
    }
    el.innerHTML = `<b>${esc(label)}</b> · ${esc(j.status)} · ${esc(j.message || "")}<div class="bar"><div style="width:${(j.progress || 0) * 100}%"></div></div>` +
      (j.error ? `<div class="msg err">${esc(j.error)}</div>` : "");
    if (["queued", "running"].includes(j.status) && j.id) {
      const cancel = document.createElement("button");
      cancel.textContent = "Cancel job";
      cancel.onclick = async () => {
        cancel.disabled = true;
        try { await api(`/api/jobs/${encodeURIComponent(id)}/cancel`, {}); }
        catch (e) { toast(e.message); cancel.disabled = false; }
      };
      el.appendChild(cancel);
    }
    if (j.status === "done") {
      if (isImport && j.result?.path) {
        el.innerHTML = `<div class="msg info">${j.result.runtime_verified ? "Verified checkpoint" : "Checkpoint copy"} saved to ${esc(j.result.path)}.</div>`;
      } else {
        el.remove();
        toast(label + " finished");
      }
    }
    if (["done", "failed", "interrupted", "cancelled"].includes(j.status)) {
      S.watching.delete(id);
      updateBadge();
      if (onDone) {
        try { await onDone(j); } catch (e) { toast(e.message); }
      }
      renderJobs().catch(() => {});
      return;
    }
    setTimeout(tick, 1000);
  };
  tick();
}

async function renderJobs() {
  const r = await api("/api/jobs");
  const active = ["queued", "running", "cancelling", "finalizing"];
  const running = r.jobs.filter((j) => active.includes(j.status));
  S.activeImports = new Set(running.filter((j) => j.type === "import_ollama").map((j) => j.model));
  if (S.data?.model.source === "ollama" && S.data.model.import_dir) updateImportControls();
  for (const j of running) {
    watchJob(j.id, j.type, showJobResult);
  }
  const history = r.jobs.filter((j) => !active.includes(j.status)).slice(0, 10);
  $("#jobCenter").hidden = !running.length && !history.length;
  const short = (text) => text.length > 160 ? text.slice(0, 157) + "…" : text;
  const rows = history.map((j) => {
    const detail = j.status === "done" ? "" : j.error || j.message || "";
    return `<div class="job-row"><span class="chip ${esc(j.status)}">${esc(j.status)}</span>
      <div class="job-text"><b>${esc(JOB_LABEL[j.type] || j.type)}</b> <span class="muted">${esc(j.model || "")}</span>
        ${detail ? `<div class="small muted" title="${esc(detail)}">${esc(short(detail))}</div>` : ""}</div>
      <span class="small muted">${esc((j.updated_at || "").replace("T", " ").slice(0, 16))}</span>
      ${j.has_result ? `<button class="jobDetails" data-id="${esc(j.id)}">Result</button>` : ""}
      ${j.status !== "done" ? `<button class="resume" data-id="${esc(j.id)}" data-type="${esc(j.type)}">${j.type === "sweep" ? "Resume sweep" : "Retry"}</button>` : ""}</div>`;
  }).join("");
  $("#resumable").innerHTML = history.length ? `<details class="history"><summary>Recent jobs (${history.length})</summary>${rows}</details>` : "";
  document.querySelectorAll(".resume").forEach((b) => b.onclick = async () => {
    b.disabled = true;
    try {
      await api(`/api/jobs/${encodeURIComponent(b.dataset.id)}/resume`, {});
      b.closest(".job").remove();
      watchJob(b.dataset.id, b.dataset.type, showJobResult);
    } catch (e) { toast(e.message); b.disabled = false; }
  });
  document.querySelectorAll(".jobDetails").forEach((b) => b.onclick = async () => {
    try { await showJobResult(await api("/api/jobs/" + encodeURIComponent(b.dataset.id))); }
    catch (e) { toast(e.message); }
  });
}

async function showJobResult(job) {
  const result = job.result;
  if (!result) {
    renderJobs().catch(() => {});
    return;
  }
  if (job.type === "sweep") {
    if (job.args.path === S.path) await refreshExperiments();
    $("#jobResult").innerHTML = sweepResults(result, job.args.path === S.path);
    document.querySelectorAll(".sweepUse").forEach((button) => button.onclick = () => {
      const candidate = result.candidates[+button.dataset.index];
      applyPlan(candidate.plan);
      $("#expSel").value = candidate.id;
    });
  } else if (job.type === "export" && job.args.path === S.path) {
    showExportResult(job);
    go("#export");
  } else if (job.type === "compare") {
    $("#jobResult").innerHTML = `<div>Comparison verdict: ${esc(result.verdict)}
      ${result.report?.html ? ` · <a target="_blank" href="/reports/${encodeURIComponent(result.id)}.html">Open detailed report</a>` : ""}
      ${result.error ? `<div class="msg err">${esc(result.error)}</div>` : ""}</div>`;
    if (job.args.path === S.path) await refreshExperiments();
  } else if (job.type === "import_ollama") {
    $("#jobResult").innerHTML = `<div class="msg info">Checkpoint at <code>${esc(result.path)}</code></div>`;
    const open = document.createElement("button");
    open.textContent = "Inspect checkpoint";
    open.onclick = () => { $("#path").value = result.path; inspect(); };
    $("#jobResult").appendChild(open);
  } else {
    if (["experiment", "diagnose"].includes(job.type) && job.args.path === S.path) await refreshExperiments();
    const details = job.type === "analyze" ? { evidence: result.evidence, methods: result.methods } : result;
    $("#jobResult").innerHTML = `<pre>${esc(JSON.stringify(details, null, 2))}</pre>`;
  }
}

function sweepResults(result, currentModel) {
  const rows = result.candidates.map((x, i) => {
    const m = x.measurements || {}, b = m.benchmark || {}, comp = m.comparison || {};
    const reasons = [x.error, x.selection_blocker, ...(m.verdict?.violations || []),
                     ...(m.verdict?.missing_measurements || [])].filter(Boolean);
    return `<tr><td>${esc(planName(x.plan))}${x.id === result.recommendation?.id ? " (recommended)" : ""}</td>
      <td>${esc(x.verdict)}${x.reused ? " · reused" : ""}</td><td>${gb(m.checkpoint_bytes)}</td>
      <td>${esc(b.generation_tps ?? "—")}${b.method?.primary_context_tokens ? ` @ ${esc(b.method.primary_context_tokens)} tokens` : ""}</td><td>${gb(b.peak_memory_bytes)}</td>
      <td>${esc(comp.weighted?.probe_pass_ratio ?? "—")}</td><td>${reasons.map(esc).join("<br>")}</td>
      <td>${currentModel && result.ranked.some((candidate) => candidate.id === x.id) ?
        `<button class="sweepUse" data-index="${i}">Use</button>` : ""}</td></tr>`;
  }).join("");
  return `<h3>Measured sweep</h3>${result.stop_reason ? `<p>${esc(result.stop_reason)}</p>` : ""}
    <table class="tbl"><tr><th>Plan</th><th>Verdict</th><th>Size</th><th>Decode tok/s</th><th>Peak memory</th>
    <th>Probe ratio</th><th>Policy findings</th><th></th></tr>${rows}</table>`;
}
function comparisonDetails(x) {
  const baseline = new Map((x.baseline_benchmark?.contexts || []).map((row) => [row.target_prompt_tokens, row]));
  const after = new Map((x.benchmark?.contexts || []).map((row) => [row.target_prompt_tokens, row]));
  const lengths = [...new Set([...baseline.keys(), ...after.keys()])].sort((a, b) => a - b);
  const cell = (row, metric, format) => {
    const value = row?.summary?.[metric];
    if (!value || !value.samples) return "—";
    return `${format(value.median)} (${format(value.min)}–${format(value.max)}, n=${esc(value.samples)})`;
  };
  const metrics = [["ttft_seconds", (n) => esc(Number(n).toFixed(2))], ["prompt_tps", esc],
                   ["generation_tps", esc], ["peak_memory_bytes", gb]];
  const rows = lengths.map((tokens) => `<tr><td>${esc(tokens)}</td>${metrics.map(([metric, format]) =>
    `<td>${cell(baseline.get(tokens), metric, format)} → ${cell(after.get(tokens), metric, format)}</td>`).join("")}</tr>`).join("");
  const kinds = Object.entries(x.probe_kinds || {}).map(([kind, m]) =>
    `<div>${esc(kind)} · ${esc(m.baseline_passed)}/${esc(m.baseline_tested)} → ${esc(m.candidate_passed)}/${esc(m.candidate_tested)} passed
      · ${esc(m.unavailable)} unavailable · ${esc(m.regressions)} regressions</div>`).join("");
  if (!rows && !kinds) return "";
  return `<details class="small"><summary>Before and after</summary>${kinds}
    ${rows ? `<table class="tbl"><tr><th>Prompt tokens</th><th>First token (s)</th><th>Prefill tok/s</th>
      <th>Decode tok/s</th><th>Peak memory</th></tr>${rows}</table>` : ""}</details>`;
}

async function refreshExperiments() {
  const path = S.path;
  if (!path) return;
  renderJobs().catch(() => {});
  const r = await api("/api/experiments?path=" + encodeURIComponent(path));
  if (S.path !== path) return;
  S.experiments = r.experiments;
  const pareto = new Set(r.measured_pareto);
  $("#expTable").innerHTML = `<tr><th>Experiment</th><th>Plan</th><th>Verdict</th><th>Weighted (held-out)</th><th>Largest regressions</th><th>Checkpoint</th><th>tok/s</th><th>J/token</th><th></th></tr>` +
    r.experiments.map((x) => `<tr><td><code>${esc(x.id)}</code><div class="small muted">${esc(x.kind)} · ${esc(x.created_at)}</div>${pareto.has(x.id) ? '<span class="ev measured">pareto</span>' : ""}</td>
      <td class="small">${esc(planName(x.plan))}</td>
      <td><span class="verdict ${esc(x.verdict || "unknown")}">${esc(x.verdict || x.status)}</span>${(x.violations || []).map((v) => `<div class="small muted">${esc(v)}</div>`).join("")}${x.missing_measurements?.length ? `<details class="small"><summary>Insufficient evidence</summary>${x.missing_measurements.map((m) => `<div>${esc(m)}</div>`).join("")}</details>` : ""}${x.error ? `<div class="msg err small">${esc(x.error)}</div>` : ""}</td>
      <td class="small">${x.weighted ? `PPL ${x.weighted.ppl_delta_pct}% · KL ${x.weighted.kl} · top-1 ${x.weighted.top1_agreement} · probes ×${x.weighted.probe_pass_ratio} ${ev("measured")}` : "—"}
        ${comparisonDetails(x)}</td>
      <td class="small">${(x.largest_regressions || []).map((r) => `${esc(r[0])}: ${esc(r[1])}%`).join("<br>")}</td>
      <td class="num">${x.checkpoint_bytes ? gb(x.checkpoint_bytes) : "—"}</td><td class="num">${x.generation_tps ?? "—"}</td><td class="num">${x.joules_per_token ?? "unknown"}</td>
      <td>${x.has_report ? `<a target="_blank" href="/reports/${encodeURIComponent(x.id)}.html">Report</a>` : ""}
        ${x.verdict === "fail" && x.kind === "experiment" ? `<button class="diag" data-id="${esc(x.id)}">Diagnose</button>` : ""}</td></tr>`).join("");
  document.querySelectorAll(".diag").forEach((b) => b.onclick = () => {
    const x = S.experiments.find((e) => e.id === b.dataset.id);
    startJob("diagnose", { path: S.path, plan: x.plan, policy: policy(), parent_id: x.id }, (j) => {
      refreshExperiments();
      if (j.result) toast(`Primary cause: ${j.result.primary_cause || "n/a"}${j.result.interaction_detected ? " (interaction detected)" : ""}`);
    });
  });
  const selected = $("#expSel").value;
  const exportable = r.experiments.filter((x) => ["experiment", "sweep"].includes(x.kind) && x.status === "done");
  $("#expSel").innerHTML = `<option value="">— none (requires override) —</option>` + exportable
    .map((x) => `<option value="${esc(x.id)}">${esc(x.id)} · ${esc(planName(x.plan))} · ${esc(x.verdict)}</option>`).join("");
  if (exportable.some((x) => x.id === selected)) $("#expSel").value = selected;
}
function planName(p) {
  if (!p) return "";
  const parts = [];
  if (p.expert_prune_ratio) parts.push(`experts-${Math.round(p.expert_prune_ratio * 100)}%`);
  if (p.remove_layers?.length) parts.push(`layers ${p.remove_layers.join(",")}`);
  if (p.attn_group_prune_ratio) parts.push(`kv-groups-${Math.round(p.attn_group_prune_ratio * 100)}%`);
  if (p.mlp_prune_ratio) parts.push(`mlp-${Math.round(p.mlp_prune_ratio * 100)}%`);
  if (p.vocab_corpus) parts.push("vocab-trim"); if (p.heal_steps) parts.push(`heal-${p.heal_steps}`);
  if (p.drop_mtp) parts.push("no-mtp"); if (p.drop_multimodal) parts.push("text-only");
  if (p.quant_recipe) parts.push(p.quant_recipe); else if (p.quant_bits) parts.push(`q${p.quant_bits}`);
  return parts.join(" + ") || "baseline";
}

// ------------------------------------------------------------------ export
$("#runExport").onclick = () => {
  const name = S.data.model.name, id = $("#expSel").value, out = $("#outDir").value.trim();
  if ($("#approveName").value.trim() !== name) return toast(`Type the exact model name "${name}" to approve.`);
  if (!out) return toast("Choose an output directory.");
  const exp = S.experiments.find((e) => e.id === id);
  if (!$("#override").checked && exp?.verdict !== "pass") {
    return toast("Select an experiment with a passing verdict before exporting.");
  }
  const plan = exp ? exp.plan : S.lastEstimate?.plan;
  if (!plan) return toast("Wait for a plan estimate or select an experiment.");
  const path = S.path;
  startJob("export", { path, plan, out_dir: out, policy: exp?.policy || policy(), approved: true,
                        experiment_id: id || null, allow_unvalidated: $("#override").checked }, (j) => {
    if (S.path === path) {
      refreshExperiments();
      showExportResult(j);
      go("#export");
    }
  });
  go("#export");
};

function showExportResult(job) {
  const result = job.result, validation = result?.manifest?.validation;
  S.exportPath = validation === "validated" && result.verdict === "pass" ? result.output_path : null;
  $("#deployOllamaControls").hidden = !S.exportPath;
  $("#exportOut").innerHTML = result ?
    `<div class="msg info">Exported to <code>${esc(result.output_path)}</code> · verdict <span class="verdict ${esc(result.verdict)}">${esc(result.verdict)}</span>
      ${validation?.startsWith("OVERRIDE") ? `<div>${esc(validation)}</div>` : ""}
      ${result.report?.json ? ` · <a target="_blank" href="/reports/${esc(result.id)}.html">open report</a>` :
      `<div>Embedded report <code>${esc(result.report?.html || "")}</code></div>`}</div>` :
    `<div class="msg err">${esc(job.error || job.message || job.status)}</div>`;
}

$("#deployOllama").onclick = () => {
  const tag = $("#deployOllamaTag").value.trim();
  if (!S.exportPath || !tag) return toast("Enter a new Ollama tag for the verified export.");
  startJob("deploy_ollama", {path: S.exportPath, tag, approved: true}, showJobResult);
};
