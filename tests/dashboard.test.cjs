const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");
const { join } = require("node:path");

const web = join(__dirname, "../src/snugllm/server/web");
const html = fs.readFileSync(join(web, "index.html"), "utf8");
const script = fs.readFileSync(join(web, "app.js"), "utf8");
const measurement = (value) => ({ value, evidence: "theoretical" });

function report(path, { source = "checkpoint", status = "experimental", importBlocker = null, calibrationBlocker = null } = {}) {
  return {
    model: { name: path, path, source, import_blocker: importBlocker, custom_code_files: [],
             import_dir: source === "ollama" ? "~/Models/qwen4-test" : null },
    architecture: { kind: ["moe"], num_layers: 1, layers: [], notes: [], total_params: 8 },
    adapter: { name: "Test adapter", capabilities: { experts: { status } }, protected_layers: [], limitations: [] },
    baseline_estimate: { memory: { fits_in_memory: measurement(true) } },
    opportunities: [], calibration_blocker: calibrationBlocker,
  };
}

function estimate(name) {
  return {
    plan: { name, remove_layers: [] },
    estimate: {
      sizes: { savings_pct: measurement(0), final_params: measurement(8) },
      memory: { fits_in_memory: measurement(true) },
      speed: { decode_tps_upper_bound: measurement(null) },
      risk_items: [], warnings: [], errors: [],
    },
    compat: { order: ["experts"], warnings: [], errors: [] },
  };
}

function dashboard(handler, activeJobs = [], localModels = []) {
  const elements = new Map();
  const timers = new Map();
  const toasts = [];
  const radios = [{ value: "", checked: true }, { value: "4", checked: false }];
  const controls = {
    "#ctlLayers": ["#lyCount"], "#ctlExperts": ["#exRatio"], "#ctlMlp": ["#mlRatio"],
    "#ctlQuant": ["#gs"], "#ctlHeads": ["#hdRatio"], "#ctlVocab": ["#vocabCorpus"], "#ctlHeal": ["#heal"],
  };

  function el(selector) {
    if (selector === 'input[name=q][value=""]') {
      return { set checked(value) { radios[0].checked = value; if (value) radios[1].checked = false; } };
    }
    if (selector === "input[name=q]:checked") return radios.find((radio) => radio.checked);
    if (selector.startsWith("#") && !selector.includes(" ")) {
      assert.ok(html.includes(`id="${selector.slice(1)}"`), `Missing HTML control ${selector}`);
    }
    if (!elements.has(selector)) {
      elements.set(selector, {
        hidden: true, disabled: false, style: {}, value: "", innerHTML: "", addEventListener() {},
        classList: { toggle() {} },
        getContext() { return { scale() {}, clearRect() {} }; },
        appendChild(child) { if (selector === "#toast") toasts.push(child.textContent); },
        prepend(child) { this.firstChild = child; },
        querySelectorAll() {
          return selector === "#ctlQuant" ? [...radios, el("#gs")] : (controls[selector] || []).map(el);
        },
      });
    }
    return elements.get(selector);
  }

  vm.runInNewContext(script, {
    document: { querySelector: el, querySelectorAll: (selector) => selector === "input[name=q]" ? radios : [],
                createElement: () => ({appendChild() {}, remove() {}}) },
    localStorage: { getItem: () => null, setItem() {} },
    location: { hash: "" },
    devicePixelRatio: 1,
    setTimeout(callback, delay) {
      const id = Symbol();
      if (delay !== 6000) timers.set(id, {callback, delay});
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    fetch: async (url, options) => {
      const routes = { "/api/hardware": {}, "/api/models": {models: localModels},
        "/api/machine": {os: "Windows", memory_bytes: 16 * 2 ** 30, gpu: null, vram_bytes: null, ram_budget_bytes: 12 * 2 ** 30} };
      const data = (url === "/api/jobs" && !options.body ? {jobs: activeJobs} : routes[url]) ?? (
        url.startsWith("/api/experiments?") ? {experiments: [], measured_pareto: []}
        : await handler(url, options.body ? JSON.parse(options.body) : undefined)
      );
      return { ok: true, json: async () => data };
    },
  });
  return {
    el, radios, toasts,
    async inspect(path) {
      el("#path").value = path;
      await el("#inspect").onclick();
    },
    async runTimer(delay) {
      const next = [...timers].find(([, timer]) => timer.delay === delay);
      assert.ok(next, `No scheduled ${delay}ms timer`);
      const [id, {callback}] = next;
      timers.delete(id);
      await callback();
      await new Promise(setImmediate);
    },
    requestEstimate() { return this.runTimer(150); },
  };
}

test("inspection shows the Ollama runtime blocker even when no healing capability is returned", async () => {
  const ui = dashboard((url) => {
    assert.equal(url, "/api/inspect");
    return report("qwen4:test", {
      source: "ollama", status: "inspection-only", importBlocker: "Install mlx-vlm.",
    });
  });
  await ui.inspect("qwen4:test");
  assert.deepEqual(ui.toasts, []);
  assert.equal(ui.el("#content").hidden, false);
  assert.equal(ui.el("#planner").hidden, true);
  assert.match(ui.el("#modelState").textContent, /inspection only/);
  assert.equal(ui.el("#nextAction").href, "#ollamaImport");
  assert.equal(ui.el("#runOllamaImport").disabled, true);
  assert.equal(ui.el("#ollamaImportBlocker").textContent, "Install mlx-vlm.");
  assert.match(ui.el("#ollamaImportHelp").textContent, /Ollama tag is read-only/);
  assert.equal(ui.el("#calibrationControls").hidden, true);
  assert.match(ui.el("#calibrationBlocker").textContent, /standalone checkpoint/);
  assert.doesNotMatch(ui.el("#layerHelp").textContent, /Click/);
});

test("Ollama import submits the default folder once and opens the verified expert-pruning planner", async () => {
  const target = "/Users/test/Models/qwen4-test";
  let submissions = 0;
  let polls = 0;
  const ui = dashboard((url, request) => {
    if (url === "/api/inspect") {
      if (request.path === "qwen4:test") {
        return report(request.path, {source: "ollama", status: "inspection-only"});
      }
      assert.equal(request.path, target);
      return report(target, {calibrationBlocker: "Calibration exceeds the memory budget."});
    }
    if (url === "/api/jobs") {
      submissions++;
      assert.equal(request.type, "import_ollama");
      assert.equal(request.args.tag, "qwen4:test");
      assert.equal(request.args.out_dir, "~/Models/qwen4-test");
      return {id: "copy"};
    }
    assert.equal(url, "/api/jobs/copy");
    polls++;
    if (polls === 1) return {status: "running", message: "checking checkpoint", progress: 0.95};
    if (polls === 2) return {error: "temporary status error"};
    return {status: "done", result: {path: target, runtime_verified: true}};
  });
  await ui.inspect("qwen4:test");
  assert.equal(ui.el("#planner").hidden, true);
  assert.equal(ui.el("#ollamaOut").value, "~/Models/qwen4-test");
  await ui.el("#runOllamaImport").onclick();
  await ui.el("#runOllamaImport").onclick();
  await new Promise(setImmediate);
  assert.equal(submissions, 1);
  assert.equal(ui.el("#ollamaOut").disabled, true);
  assert.match(ui.el("#ollamaImportJob").firstChild.innerHTML, /checking checkpoint/);
  await ui.runTimer(1000);
  assert.match(ui.el("#ollamaImportJob").firstChild.innerHTML, /temporary status error/);
  await ui.runTimer(1000);
  assert.equal(ui.el("#path").value, target);
  assert.equal(ui.el("#planner").hidden, false);
  assert.equal(ui.el("#exRatio").disabled, false);
  ui.el("#allowTextOnly").checked = true;
  ui.el("#allowTextOnly").oninput();
  assert.equal(ui.el("#optTextOnly").checked, true);
  assert.equal(ui.el("#lyCount").disabled, true);
  assert.equal(ui.el("#calibrationBlocker").textContent, "Calibration exceeds the memory budget.");
  assert.deepEqual(ui.toasts, []);
});

test("switching models clears the old plan and ignores its pending estimate", async () => {
  let resolveOld;
  const pending = new Promise((resolve) => { resolveOld = resolve; });
  const ui = dashboard((url, request) => {
    if (url === "/api/inspect") return report(request.path);
    assert.equal(url, "/api/estimate");
    if (request.path === "first") return pending;
    assert.equal(request.plan.quant_bits, null);
    assert.equal(request.plan.drop_mtp, false);
    assert.equal(request.plan.drop_multimodal, false);
    return estimate("Current model");
  });

  await ui.inspect("first");
  const oldRequest = ui.requestEstimate();
  ui.radios[0].checked = false;
  ui.radios[1].checked = true;
  ui.el("#dropMtp").checked = true;
  ui.el("#dropMm").checked = true;
  await ui.inspect("second");
  assert.equal(ui.el("#runExp").disabled, true);
  assert.equal(ui.el("#heal").disabled, true);
  await ui.requestEstimate();
  assert.equal(ui.el("#runExp").disabled, false);
  assert.equal(ui.el("#planNext").hidden, false);
  resolveOld(estimate("Old model"));
  await oldRequest;
  assert.match(ui.el("#estimate").innerHTML, /Current model/);
  assert.doesNotMatch(ui.el("#estimate").innerHTML, /Old model/);
  assert.deepEqual(ui.toasts, []);
});

test("reload reconnects to a sweep and shows the completed candidate", async () => {
  const args = {path: "/original"};
  const activeJobs = [{id: "sweep1", type: "sweep", model: args.path, status: "running"}];
  let polls = 0;
  const ui = dashboard((url) => {
    assert.equal(url, "/api/jobs/sweep1");
    if (++polls === 1) return {id: "sweep1", type: "sweep", status: "running", message: "candidate 1/2"};
    activeJobs[0].status = "done";
    const candidate = {id: "candidate", verdict: "pass", plan: {expert_prune_ratio: 0.10},
                       measurements: {benchmark: {generation_tps: 30, method: {primary_context_tokens: 8064}}}};
    return {id: "sweep1", type: "sweep", args, status: "done",
            result: {candidates: [candidate], ranked: [candidate], recommendation: candidate}};
  }, activeJobs);
  await new Promise(setImmediate);
  assert.match(ui.el("#jobs").firstChild.innerHTML, /candidate 1\/2/);
  await ui.runTimer(1000);
  assert.match(ui.el("#jobResult").innerHTML, /experts-10% \(recommended\)/);
  assert.match(ui.el("#jobResult").innerHTML, /30 @ 8064 tokens/);
  assert.deepEqual(ui.toasts, ["Measured sweep finished"]);
});

test("an inspection-only standalone model can open a failed comparison report", async () => {
  const ui = dashboard((url, request) => {
    if (url === "/api/inspect") return report(request.path, {status: "inspection-only"});
    if (url === "/api/jobs") {
      assert.equal(request.type, "compare");
      assert.equal(request.args.path, "/original");
      assert.equal(request.args.modified_path, "/modified");
      assert.equal(request.args.context_length, 4096);
      return {id: "compare1"};
    }
    assert.equal(url, "/api/jobs/compare1");
    return {status: "done", type: "compare", args: {path: "/original"},
            result: {id: "compare1", verdict: "fail", report: {html: "/compare1.html"}}};
  });
  await ui.inspect("/original");
  assert.equal(ui.el("#planner").hidden, true);
  assert.equal(ui.el("#experiments").hidden, false);
  ui.el("#comparePath").value = "/modified";
  ui.el("#compareContext").value = "4096";
  ui.el("#runCompare").onclick();
  await new Promise(setImmediate);
  assert.match(ui.el("#jobResult").innerHTML, /Comparison verdict: fail/);
  assert.match(ui.el("#jobResult").innerHTML, /\/reports\/compare1\.html/);
});

test("a GGUF file opens as inspect-only without Ollama actions", async () => {
  const ui = dashboard((url, request) => {
    assert.equal(url, "/api/inspect");
    return {model: {name: "Tiny", path: request.path, source: "gguf"},
            gguf_metadata: {fields: [["Architecture", "llama"], ["Quantization", "Q4_K 100%"]],
                            reported_by: "the GGUF file header"}};
  });
  await ui.inspect("/models/tiny.gguf");
  assert.equal(ui.el("#ollamaMetadata").hidden, false);
  assert.equal(ui.el("#content").hidden, true);
  assert.equal(ui.el("#benchMetadataOllama").hidden, true);
  assert.match(ui.el("#ollamaFields").innerHTML, /Architecture[\s\S]*llama/);
  assert.match(ui.el("#metadataNote").textContent, /inspected here but not pruned/);
  assert.deepEqual(ui.toasts, []);
});

test("search, choose, approve and download a model, then inspect and run static analysis", async () => {
  const seen = [];
  const ui = dashboard((url, request) => {
    seen.push(url);
    if (url.startsWith("/api/hub/search")) {
      assert.match(url, /q=qwen%20moe&format=safetensors/);
      return {results: [{repo: "o/qwen-moe", format: "safetensors", params: 3e9, downloads: 1500, likes: 3,
                         updated: "2026-01-02", gated: false}]};
    }
    if (url.startsWith("/api/hub/sizes")) {
      assert.match(url, /repos=o%2Fqwen-moe/);
      return {sizes: {"o/qwen-moe": 6 * 2 ** 30}};
    }
    if (url.startsWith("/api/hub/preview")) {
      assert.match(url, /repo=o%2Fqwen-moe/);
      return {repo: "o/qwen-moe", format: "safetensors", choices: [], bytes: 2 * 2 ** 30, free_bytes: 100 * 2 ** 30, fits: true};
    }
    if (url === "/api/jobs") {
      if (request.type === "download_hf") {
        assert.deepEqual(request.args, {repo: "o/qwen-moe", choice: null, approved: true});
        return {id: "dl"};
      }
      assert.equal(request.type, "analyze");
      assert.equal(request.args.mode, "static");
      assert.equal(request.args.path, "/cache/snap");
      return {id: "an"};
    }
    if (url === "/api/jobs/dl") return {status: "done", result: {path: "/cache/snap", format: "safetensors"}};
    if (url === "/api/jobs/an") return {status: "running", message: "analysing"};
    assert.equal(url, "/api/inspect");
    assert.equal(request.path, "/cache/snap");
    return report(request.path);
  });
  ui.el("#hubQuery").value = "qwen moe";
  ui.el("#hubFormat").value = "safetensors";
  await ui.el("#hubSearch").onclick();
  assert.match(ui.el("#hubResults").innerHTML, /o\/qwen-moe/);
  assert.match(ui.el("#hubResults").innerHTML, /3\.0 B/);
  assert.ok(!seen.includes("/api/jobs"), "searching must not start a download");
  await ui.el("#hubResults").onclick({target: {closest: (sel) => sel === "button[data-repo]" ? {dataset: {repo: "o/qwen-moe"}} : null}});
  assert.equal(ui.el("#hubChoice").hidden, false);
  assert.match(ui.el("#hubGo").textContent, /Download 2\.00 GiB and analyse/);
  assert.ok(!seen.includes("/api/jobs"), "choosing must not start a download");
  await ui.el("#hubGo").onclick();
  for (let i = 0; i < 6; i++) await new Promise(setImmediate);
  assert.equal(ui.el("#path").value, "/cache/snap");
  assert.equal(ui.el("#content").hidden, false);
  assert.ok(seen.filter((u) => u === "/api/jobs").length >= 2, "analysis job submitted after the download");
  assert.deepEqual(ui.toasts.filter((t) => !/finished/.test(t)), []);
});

test("a GGUF download asks for a file and skips analysis", async () => {
  const jobs = [];
  const ui = dashboard((url, request) => {
    if (url.startsWith("/api/hub/preview")) {
      return {repo: "o/m-GGUF", format: "gguf", free_bytes: 50 * 2 ** 30,
              choices: [{name: "m-Q4_K_M", bytes: 2 ** 30, fits: true}, {name: "m-Q8_0", bytes: 60 * 2 ** 30, fits: false}]};
    }
    if (url === "/api/jobs") { jobs.push(request); return {id: "dl"}; }
    if (url === "/api/jobs/dl") return {status: "done", result: {path: "/cache/m-Q4_K_M.gguf", format: "gguf"}};
    assert.equal(url, "/api/inspect");
    return {model: {name: "m", path: request.path, source: "gguf"},
            gguf_metadata: {fields: [["Architecture", "llama"]], reported_by: "the GGUF file header"}};
  });
  await ui.el("#hubResults").onclick({target: {closest: (sel) => sel === "button[data-repo]" ? {dataset: {repo: "o/m-GGUF"}} : null}});
  assert.match(ui.el("#hubFile").innerHTML, /m-Q8_0[^<]*\(not enough disk\)/);
  assert.equal(ui.el("#hubFile").value, "m-Q4_K_M");
  ui.el("#hubFile").value = "m-Q4_K_M";
  await ui.el("#hubGo").onclick();
  for (let i = 0; i < 6; i++) await new Promise(setImmediate);
  assert.deepEqual(jobs.map((j) => j.type), ["download_hf"]);
  assert.equal(jobs[0].args.choice, "m-Q4_K_M");
  assert.equal(ui.el("#ollamaMetadata").hidden, false);
});

test("Ollama library search lists tags, prefers an MLX tag, pulls on approval and opens the tag", async () => {
  const jobs = [];
  const ui = dashboard((url, request) => {
    if (url.startsWith("/api/ollama/search")) {
      assert.match(url, /q=qwen3/);
      return {results: [{name: "qwen3", description: "Qwen3 models", capabilities: ["tools"], sizes: ["8b", "30b"],
                         pulls: "46.3M", tags: 58, updated: "1y"}]};
    }
    if (url.startsWith("/api/ollama/tags")) {
      assert.match(url, /model=qwen3/);
      return {tags: [{tag: "qwen3:8b", size: "5.2GB", context: "40K", cloud: false, mlx_hint: false},
                     {tag: "qwen3:30b-nvfp4", size: "19GB", context: "256K", cloud: false, mlx_hint: true},
                     {tag: "qwen3:480b-cloud", size: null, context: "256K", cloud: true, mlx_hint: false}]};
    }
    if (url === "/api/jobs") { jobs.push(request); return {id: "pull"}; }
    if (url === "/api/jobs/pull") return {status: "done", result: {path: "qwen3:30b-nvfp4", tag: "qwen3:30b-nvfp4"}};
    assert.equal(url, "/api/inspect");
    assert.equal(request.path, "qwen3:30b-nvfp4");
    return report(request.path, {source: "ollama", status: "inspection-only"});
  });
  ui.el("#hubSource").value = "ollama";
  ui.el("#hubSource").onchange();
  assert.equal(ui.el("#hubFormat").hidden, true);
  ui.el("#hubQuery").value = "qwen3";
  await ui.el("#hubSearch").onclick();
  assert.match(ui.el("#hubResults").innerHTML, /46\.3M pulls/);
  await ui.el("#hubResults").onclick({target: {closest: (sel) => sel === "button[data-repo]" ? {dataset: {repo: "qwen3"}} : null}});
  assert.doesNotMatch(ui.el("#hubFile").innerHTML, /cloud/);
  assert.equal(ui.el("#hubFile").value, "qwen3:30b-nvfp4");
  assert.equal(jobs.length, 0, "nothing is pulled before approval");
  await ui.el("#hubGo").onclick();
  for (let i = 0; i < 6; i++) await new Promise(setImmediate);
  assert.deepEqual(jobs.map((j) => [j.type, j.args.tag, j.args.approved]), [["pull_ollama", "qwen3:30b-nvfp4", true]]);
  assert.equal(ui.el("#path").value, "qwen3:30b-nvfp4");
  assert.equal(ui.el("#content").hidden, false);
});

test("one box: a pasted path or Ollama tag opens directly instead of searching", async () => {
  const opened = [];
  const ui = dashboard((url, request) => {
    assert.equal(url, "/api/inspect", `unexpected request ${url}`);
    opened.push(request.path);
    return report(request.path);
  });
  for (const value of ["./models/qwen3-q8", "qwen4:35b-a3b-nvfp4", "./models/tiny.gguf"]) {
    ui.el("#hubQuery").value = value;
    await ui.el("#hubSearch").onclick();
  }
  assert.deepEqual(opened, ["./models/qwen3-q8", "qwen4:35b-a3b-nvfp4", "./models/tiny.gguf"]);
  assert.equal(ui.el("#currentModel").hidden, false);
  assert.equal(ui.el("#currentName").textContent, "./models/tiny.gguf");
});

test("local list shows only prunable models, and Copy and prune starts the copy without another click", async () => {
  const local = [
    {name: "Qwen/Qwen3-0.6B", path: "/hf/qwen3", source: "huggingface"},
    {name: "qwen4:test", path: "qwen4:test", source: "ollama"},
    {name: "nomic-embed-text:latest", path: "nomic-embed-text:latest", source: "ollama"},
    {name: "tiny.gguf", path: "/hf/tiny.gguf", source: "gguf"},
  ];
  const status = {"/hf/qwen3": "ready", "qwen4:test": "copy", "nomic-embed-text:latest": "inspect", "/hf/tiny.gguf": "inspect"};
  const jobs = [];
  const ui = dashboard((url, request) => {
    if (url.startsWith("/api/models/readiness?")) {
      const path = new URLSearchParams(url.split("?")[1]).get("path");
      return {status: status[path], reason: "why"};
    }
    if (url === "/api/inspect") return report(request.path, {source: "ollama", status: "inspection-only"});
    if (url === "/api/jobs") { jobs.push(request); return {id: "copy"}; }
    return {status: "running", message: "copying", progress: 0.1};
  }, [], local);
  for (let i = 0; i < 5; i++) await new Promise(setImmediate);
  assert.equal(ui.el("#localSection").hidden, false);
  assert.match(ui.el("#localHidden").textContent, /^2 other local models aren't shown because they can't be pruned/);
  const button = {dataset: {open: "qwen4:test", copy: "1"}};
  await ui.el("#localModels").onclick({target: {closest: (sel) => sel === "button[data-open]" ? button : null}});
  await new Promise(setImmediate);
  assert.deepEqual(jobs.map((j) => [j.type, j.args.tag, j.args.out_dir]), [["import_ollama", "qwen4:test", "~/Models/qwen4-test"]]);
});

test("Will it run? shows the memory verdict, the recommendation and copyable Ollama commands", async () => {
  const asked = [];
  const ui = dashboard((url) => {
    asked.push(url);
    return {
      target: "qwen3", context: 4096, kv_type: "f16", context_known: false, recommended: "qwen3:8b", max_context: null,
      machine: {os: "Windows", memory_bytes: 16 * 2 ** 30, gpu: "RTX 3060", vram_bytes: 12 * 2 ** 30, ram_budget_bytes: 12 * 2 ** 30},
      rows: [
        {label: "qwen3:8b", weights_bytes: 5.2e9, total_bytes: 6.5e9, exact: true, tier: "fast"},
        {label: "qwen3:32b", weights_bytes: 20e9, total_bytes: 24e9, exact: true, tier: "no"},
      ],
      setup: {run: "ollama run qwen3:8b", env: [], modelfile: null},
    };
  });
  await new Promise(setImmediate);
  assert.match(ui.el("#machine").textContent, /Windows · 16.0 GiB RAM/);
  await ui.el("#hubResults").onclick({target: {closest: (sel) => sel === "button[data-fit]" ? {dataset: {fit: "qwen3"}} : null}});
  assert.deepEqual(asked, ["/api/fit?context=4096&target=qwen3"]);
  const html = ui.el("#fitOut").innerHTML;
  assert.match(html, /Best choice for this computer: qwen3:8b/);
  assert.match(html, /Runs on the GPU/);
  assert.match(html, /Does not fit/);
  assert.match(html, /data-copy="ollama run qwen3:8b"/);
  ui.el("#fitRam").value = "8";
  await ui.el("#fitRam").onchange();
  assert.equal(asked.at(-1), "/api/fit?context=4096&ram=8&target=qwen3");
  assert.match(ui.el("#machine").textContent, /computer like this one with 8 GB RAM, no GPU/);
  ui.el("#fitOs").value = "windows";
  await ui.el("#fitOs").onchange();
  assert.equal(asked.at(-1), "/api/fit?context=4096&ram=8&os=windows&target=qwen3");
  assert.match(ui.el("#machine").textContent, /Planning for a Windows PC with 8 GB RAM, no GPU/);
  assert.match(ui.el("#fitOut").innerHTML, /1 larger option doesn't fit/);
});

test("a Hugging Face model without GGUF is downloaded and built for Ollama from the fit card", async () => {
  const jobs = [];
  const ui = dashboard((url, request) => {
    if (url.startsWith("/api/fit?")) {
      return {
        target: "Qwen/Qwen3-0.6B", source: "huggingface", local_path: null, context: 4096, kv_type: "f16",
        context_known: true, recommended: "Q8_0", max_context: 32768,
        machine: {os: "Windows", memory_bytes: 8 * 2 ** 30, gpu: null, vram_bytes: null, ram_budget_bytes: 6 * 2 ** 30},
        rows: [{label: "Q8_0", weights_bytes: 6e8, total_bytes: 1.5e9, exact: false, tier: "cpu"}],
        setup: {run: null, env: [], modelfile: null},
      };
    }
    if (url === "/api/jobs") { jobs.push(request); return {id: request.type}; }
    if (url === "/api/jobs/download_hf") return {status: "done", result: {path: "/hf/qwen3"}};
    if (url === "/api/jobs/build_gguf") {
      return {status: "done", result: {gguf: "/g/qwen3-0.6b-q8_0.gguf", bytes: 6.4e8, ollama: "qwen3-0.6b:q8_0"}};
    }
    throw new Error(`unexpected ${url}`);
  });
  await ui.el("#hubResults").onclick({target: {closest: (sel) => sel === "button[data-fit]" ? {dataset: {fit: "Qwen/Qwen3-0.6B"}} : null}});
  assert.match(ui.el("#fitOut").innerHTML, /data-build="Qwen\/Qwen3-0.6B" data-quant="Q8_0" data-local=""/);
  assert.match(ui.el("#fitOut").innerHTML, /downloads the full model first/);
  const button = {dataset: {build: "Qwen/Qwen3-0.6B", quant: "Q8_0", local: "", context: "4096"}, disabled: false};
  await ui.el("#fitOut").onclick({target: {closest: (sel) => sel === "button[data-build]" ? button : null}});
  for (let i = 0; i < 10; i++) await new Promise(setImmediate);
  assert.deepEqual(jobs.map((j) => [j.type, j.args.approved]), [["download_hf", true], ["build_gguf", true]]);
  assert.equal(button.disabled, true);  // no second build from a double click
  assert.deepEqual(jobs[1].args, {source: "Qwen/Qwen3-0.6B", quant: "Q8_0", context: 4096, approved: true});
  for (let i = 0; i < 5; i++) await new Promise(setImmediate);
  assert.match(ui.el("#fitOut").innerHTML, /Ready in Ollama/);
  assert.match(ui.el("#fitOut").innerHTML, /data-copy="ollama run qwen3-0.6b:q8_0"/);
});
