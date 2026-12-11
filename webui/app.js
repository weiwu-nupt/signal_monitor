"use strict";

const $ = id => document.getElementById(id);
const mhz = n => (Number(n) / 1e6).toFixed(6);
let token = "";
let noticeTimer, state, polling = false, commanding = false, revision, viewportVersion = 0;
let selectedSignal = null, rowSignature = "";

function notice(message, error = false) {
  clearTimeout(noticeTimer);
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
  $("notice").hidden = false;
  noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 4500);
}

async function api(path, body, binary = false) {
  const headers = {Authorization: "Bearer " + token};
  const init = {headers, cache: "no-store"};
  if (body !== undefined) {
    init.method = "POST";
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  if (!response.ok) {
    if (response.status === 401) logout();
    const result = await response.json().catch(() => null);
    throw new Error(result?.error || "请求失败（" + response.status + "）");
  }
  return binary ? response : response.json();
}

function loginView(authorized) {
  $("login").hidden = authorized;
  $("workspace").hidden = !authorized;
  $("logout").hidden = !authorized;
  $("sessionState").textContent = authorized ? "服务已连接" : "未登录";
  $("sessionState").classList.toggle("online", authorized);
}

function logout() {
  token = "";
  revision = undefined;
  loginView(false);
  haltPlayback();
}

$("logout").onclick = () => { logout(); location.reload(); };
$("loginForm").onsubmit = async event => {
  event.preventDefault();
  token = $("accessToken").value.trim();
  await poll();
  if (token && !$("workspace").hidden) $("accessToken").value = "";
};

class Spectrum {
  constructor(prefix, changed = () => {}, clicked = () => {}) {
    this.el = $(prefix + "Plot");
    this.empty = $(prefix + "Empty");
    this.range = $(prefix + "Range");
    this.cursor = $(prefix + "Cursor");
    this.change = changed;
    this.click = clicked;
    this.trace = [];
    this.rows = [];
    this.ymin = -100;
    this.ymax = 0;
    new ResizeObserver(() => this.draw()).observe(this.el);
    this.el.addEventListener("wheel", e => {
      if (!this.trace.length) return;
      e.preventDefault();
      const anchor = this.frequency(e.offsetX);
      const factor = e.deltaY > 0 ? 1.35 : 0.74;
      this.viewport(anchor + (this.a - anchor) * factor, anchor + (this.b - anchor) * factor);
    }, {passive: false});
    this.el.addEventListener("dblclick", () => this.reset());
    this.el.addEventListener("pointerdown", e => {
      if (e.button !== 0 || !this.trace.length) return;
      this.drag = {x: e.offsetX, a: this.a, b: this.b};
      this.el.setPointerCapture(e.pointerId);
    });
    this.el.addEventListener("pointermove", e => {
      if (!this.trace.length) return;
      const f = this.frequency(e.offsetX);
      this.cursor.textContent = (this.basebandOnly ? "频偏 " : "") + mhz(f) + " MHz";
      if (this.drag && Math.abs(e.offsetX - this.drag.x) > 3) {
        this.drag.moved = true;
        const shift = (this.drag.x - e.offsetX) * (this.drag.b - this.drag.a) / this.plotWidth();
        this.viewport(this.drag.a + shift, this.drag.b + shift);
      }
    });
    this.el.addEventListener("pointerup", e => {
      if (this.drag && !this.drag.moved) this.click(this.frequency(e.offsetX));
      this.drag = null;
    });
    this.el.addEventListener("lostpointercapture", () => { this.drag = null; });
    this.el.addEventListener("pointerleave", () => { this.cursor.textContent = "滚轮缩放 · 拖动平移"; });
  }
  plotWidth() { return Math.max(1, this.el.clientWidth - 76); }
  frequency(x) { return this.a + Math.min(1, Math.max(0, (x - 58) / this.plotWidth())) * (this.b - this.a); }
  viewport(a, b) {
    if (!Number.isFinite(this.low)) return;
    const coverage = this.high - this.low;
    const width = Math.max(this.step || coverage / 512, Math.min(coverage, b - a));
    const center = Math.max(this.low + width / 2, Math.min(this.high - width / 2, (a + b) / 2));
    const x = Math.max(this.low, center - width / 2), y = Math.min(this.high, center + width / 2);
    if (x === this.a && y === this.b) return;
    this.a = x; this.b = y;
    this.change();
    this.draw();
  }
  reset() { this.viewport(this.low, this.high); }
  fit() {
    const levels = this.trace.filter(p => p[0] >= this.a && p[0] <= this.b).map(p => p[1]);
    if (!levels.length) return;
    this.ymax = Math.ceil((Math.max(...levels) + 3) / 10) * 10;
    this.ymin = Math.min(this.ymax - 30, Math.floor((Math.min(...levels) - 3) / 10) * 10);
    this.draw();
  }
  data(value) {
    const changed = this.low !== value.low || this.high !== value.high || this.unit !== value.unit;
    const first = !this.trace.length || changed;
    if (changed) {
      this.low = this.a = value.low;
      this.high = this.b = value.high;
    }
    this.unit = value.unit;
    this.basebandOnly = value.basebandOnly;
    this.trace = value.trace;
    this.step = value.binHz ? 8 * value.binHz : undefined;
    this.empty.hidden = !!this.trace.length;
    if (first) this.fit();
    this.draw();
  }
  draw() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    const scale = window.devicePixelRatio || 1;
    const sw = Math.round(w * scale), sh = Math.round(h * scale);
    if (this.el.width !== sw || this.el.height !== sh) { this.el.width = sw; this.el.height = sh; }
    const ctx = this.el.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const left = 58, top = 29, pw = this.plotWidth(), ph = h - 57;
    const range = this.b - this.a, delta = this.ymax - this.ymin;
    const px = f => left + (f - this.a) / range * pw;
    const py = y => top + (this.ymax - y) / delta * ph;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#9aafc5";
    ctx.textAlign = "left";
    ctx.fillText(this.unit || "dBm", left - 39, 17);
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; ++i) {
      const y = top + i * ph / 5;
      ctx.fillText((this.ymax - i * delta / 5).toFixed(0), left - 8, y + 4);
      ctx.strokeStyle = i === 0 || i === 5 ? "#334b63" : "#1d2d40";
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + pw, y); ctx.stroke();
    }
    const n = Math.max(2, Math.floor(pw / 108));
    const decimals = Math.min(6, Math.max(1, Math.ceil(-Math.log10(range / (n * 1e6))) + 1));
    if (range > 0) {
      for (let i = 0; i <= n; ++i) {
        const x = left + i * pw / n;
        ctx.textAlign = i === 0 ? "left" : i === n ? "right" : "center";
        ctx.fillText(((this.a + range * i / n) / 1e6).toFixed(decimals), x, h - 9);
        ctx.strokeStyle = i === 0 || i === n ? "#334b63" : "#1d2d40";
        ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + ph); ctx.stroke();
      }
      this.range.textContent = this.trace.length ? (this.basebandOnly ? "频偏 " : "") + mhz(this.a) + " – " + mhz(this.b) + " MHz" : "—";
    }
    if (!this.trace.length || !(range > 0)) return;
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, pw, ph); ctx.clip();
    for (const row of this.rows) {
      const a = px(row.center - row.bandwidth / 2);
      const bw = Math.max(2, px(row.center + row.bandwidth / 2) - a);
      ctx.fillStyle = row.kind === "wide" ? "#ffbb692e" : "#57c9f135";
      ctx.strokeStyle = row.id === selectedSignal ? "#ffffff" : row.kind === "wide" ? "#ffbb69" : "#57c9f1";
      ctx.fillRect(a, top, bw, ph); ctx.strokeRect(a, top, bw, ph);
    }
    ctx.strokeStyle = "#50e0ae";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    this.trace.forEach(([f, y], i) => i ? ctx.lineTo(px(f), py(y)) : ctx.moveTo(px(f), py(y)));
    ctx.stroke();
    ctx.restore();
  }
}

const livePlot = new Spectrum("live", () => { revision = undefined; ++viewportVersion; }, frequency => {
  const matches = (state?.targets || []).filter(row => Math.abs(row.center - frequency) <= row.bandwidth / 2);
  if ($("markers").checked && matches.length) selectSignal(matches.sort((a, b) => a.bandwidth - b.bandwidth)[0].id, true);
});
const replayPlot = new Spectrum("replay");
for (const [prefix, graph] of [["live", livePlot], ["replay", replayPlot]]) {
  $(prefix + "Fit").onclick = () => graph.fit();
  $(prefix + "Reset").onclick = () => graph.reset();
}

function selectSignal(id, scroll) {
  selectedSignal = id;
  for (const node of $("liveRows").children) {
    const active = Number(node.dataset.id) === id;
    node.classList.toggle("selected", active);
    if (active && scroll) node.scrollIntoView({block: "nearest", inline: "nearest"});
  }
  livePlot.draw();
}

function pickPage(history) {
  $("live").hidden = history;
  $("history").hidden = !history;
  for (const [id, on] of [["showLive", !history], ["showHistory", history]]) {
    if (on) $(id).setAttribute("aria-current", "page"); else $(id).removeAttribute("aria-current");
  }
  if (!history) haltPlayback();
}
$("showLive").onclick = () => pickPage(false);
$("showHistory").onclick = () => pickPage(true);

function pickControls(recognize) {
  $("monitor").hidden = recognize;
  $("recognition").hidden = !recognize;
  $("showMonitor").setAttribute("aria-pressed", !recognize);
  $("showRecognition").setAttribute("aria-pressed", recognize);
}
$("showMonitor").onclick = () => pickControls(false);
$("showRecognition").onclick = () => pickControls(true);

function options(element, values, fallback) {
  const label = JSON.stringify(values);
  if (element.dataset.values === label) return;
  element.dataset.values = label;
  const previous = element.value;
  element.replaceChildren(...(values.length ? values.map(value => new Option(value, value)) : [new Option(fallback, "")]));
  if (values.some(value => String(value) === previous)) element.value = previous;
  else if (fallback && values.includes(fallback)) element.value = fallback;
}

function renderLive(value) {
  if (!state) {
    for (const key of ["minimum", "maximum", "peak"]) $(key).value = value.filters[key] ?? "";
  }
  state = value;
  if (!$("center").value) $("center").value = value.centerMHz;
  options($("span"), value.spans, value.spanMHz);
  options($("step"), value.steps[$("span").value], value.stepKHz);
  options($("model"), value.models, value.models.includes("best.pt") ? "best.pt" : "服务器未提供模型");
  $("modelInfo").hidden = !value.loadedModel;
  if (value.loadedModel) {
    $("modelInfo").textContent = (value.recognizing ? "已加载：" : "上次加载：") + value.loadedModel.name + " · SHA-256 " + value.loadedModel.sha256.slice(0, 12);
    $("modelInfo").title = value.loadedModel.sha256;
  }
  $("monitorStatus").textContent = value.status;
  $("recognitionStatus").textContent = value.recognition;
  $("pause").textContent = value.paused ? "恢复画面" : "暂停画面";
  $("recognize").disabled = !value.running || value.basebandOnly || value.recognizing || !value.models.length || commanding;
  $("stopRecognition").disabled = !value.recognizing || commanding;
  $("connect").disabled = value.recognizing || commanding;
  $("disconnect").disabled = !value.connected || commanding;
  $("configure").disabled = value.recognizing || commanding;
  $("applyFilters").disabled = commanding;
  $("pause").disabled = !value.running || commanding;
  $("liveCount").textContent = value.targets.length + " 路";
  const signature = JSON.stringify(value.targets);
  if (signature !== rowSignature) {
    rowSignature = signature;
    $("liveRows").replaceChildren(...value.targets.map(row => {
      const tr = document.createElement("tr");
      tr.className = "selectable";
      tr.dataset.id = row.id;
      tr.tabIndex = 0;
      tr.onclick = () => selectSignal(row.id, false);
      tr.onkeydown = e => { if (e.key === "Enter") selectSignal(row.id, false); };
      for (const [i, content] of ["S" + String(row.id).padStart(3, "0"), mhz(row.center), mhz(row.bandwidth), row.kind === "wide" ? "宽带" : "窄带", row.status].entries()) {
        const cell = tr.insertCell();
        cell.textContent = content;
        if (i === 3) cell.className = row.kind === "wide" ? "wide" : "narrow";
      }
      return tr;
    }));
    livePlot.rows = $("markers").checked ? value.targets : [];
    selectSignal(value.targets.some(row => row.id === selectedSignal) ? selectedSignal : null, false);
  }
  if (value.trace) livePlot.data(value);
}

$("markers").onchange = () => {
  livePlot.rows = $("markers").checked ? state?.targets || [] : [];
  livePlot.draw();
};

async function poll() {
  if (!token || polling) return;
  polling = true;
  const activeToken = token, version = viewportVersion;
  try {
    const params = new URLSearchParams();
    if (revision !== undefined) params.set("rev", revision);
    if (livePlot.a > livePlot.low || livePlot.b < livePlot.high) {
      params.set("low", livePlot.a);
      params.set("high", livePlot.b);
    }
    const value = await api("/api/state?" + params);
    if (activeToken !== token) return;
    loginView(true);
    const fullRangeChanged = value.low !== livePlot.low || value.high !== livePlot.high || value.unit !== livePlot.unit;
    if (version !== viewportVersion || (fullRangeChanged && params.has("low"))) {
      delete value.trace;
      revision = undefined;
      if (fullRangeChanged) livePlot.data({...value, trace: []});
    } else {
      revision = value.revision;
    }
    renderLive(value);
  } catch (error) {
    if ($("workspace").hidden || !token) notice(error.message, true);
    else {
      $("sessionState").textContent = "服务暂不可用";
      $("sessionState").classList.remove("online");
    }
  } finally {
    polling = false;
  }
}

async function command(action, data = {}) {
  if (commanding) return;
  commanding = true;
  if (state) renderLive({...state, trace: undefined});
  try {
    await api("/api/command", {action, data});
    if (action === "apply-filters") notice("已应用筛选：范围外不显示，下轮按新条件下发");
  } catch (error) { notice(error.message, true); }
  finally {
    commanding = false;
    if (state) renderLive({...state, trace: undefined});
    poll();
  }
}

$("source").onchange = () => { $("fpgaOptions").hidden = $("source").value !== "fpga"; };
$("connect").onclick = () => command("connect", {source: $("source").value, mask: +$("mask").value, suppress_dc: $("suppressDc").checked});
$("disconnect").onclick = () => command("stop");
$("pause").onclick = () => command("pause");
$("span").onchange = () => {
  if (!state) return;
  options($("step"), state.steps[$("span").value]);
  $("step").selectedIndex = 0;
};
$("configForm").onsubmit = e => {
  e.preventDefault();
  command("configure", {center: $("center").value, span: $("span").value, step: $("step").value});
};
$("mode").onchange = () => {
  const manual = $("mode").value === "manual";
  $("automatic").hidden = manual;
  $("manual").hidden = !manual;
  for (const key of ["minimum", "maximum", "peak"]) $(key).disabled = manual;
};

$("applyFilters").onclick = () => {
  for (const key of ["minimum", "maximum", "peak"]) {
    if (!$(key).reportValidity()) return;
  }
  if (!$("peak").value) { notice("请输入检测门限", true); return; }
  command("apply-filters", {minimum: $("minimum").value, maximum: $("maximum").value, peak: $("peak").value});
};
for (const key of ["minimum", "maximum", "peak"]) {
  $(key).addEventListener("keydown", e => {
    if (e.key === "Enter") { e.preventDefault(); $("applyFilters").click(); }
  });
}

function appendTarget(center = "", width = "") {
  if ($("targetRows").childElementCount >= 256) return;
  const row = document.createElement("div");
  row.className = "target-row";
  for (const [value, label] of [[center, "中心频率"], [width, "带宽"]]) {
    const input = document.createElement("input");
    input.type = "number"; input.step = "any"; input.min = "0"; input.value = value;
    input.setAttribute("aria-label", label + " (MHz)");
    row.append(input);
  }
  const remove = document.createElement("button");
  remove.type = "button"; remove.textContent = "移除";
  remove.onclick = () => row.remove();
  row.append(remove);
  $("targetRows").append(row);
}
appendTarget();
$("addTarget").onclick = () => appendTarget();
$("csv").onchange = async () => {
  const file = $("csv").files[0];
  if (!file) return;
  try {
    if (file.size > 65536) throw new Error("CSV 文件过大");
    const lines = (await file.text()).trim().split(/\r?\n/).filter(line => line.trim());
    const parse = line => line.split(",").map(field => field.trim().replace(/^"(.*)"$/, "$1"));
    const names = parse(lines.shift() || "");
    const x = names.indexOf("center_mhz"), y = names.indexOf("bandwidth_mhz");
    if (x < 0 || y < 0 || !lines.length || lines.length > 256) throw new Error("CSV 格式无效或超出 256 条");
    const rows = lines.map(line => { const fields = parse(line); return [fields[x], fields[y]]; });
    if (rows.some(row => row.some(v => !v || !Number.isFinite(Number(v)) || Number(v) <= 0))) throw new Error("CSV 中包含无效频率或带宽");
    $("targetRows").replaceChildren();
    rows.forEach(row => appendTarget(...row));
    notice("已导入 " + rows.length + " 路信号");
  } catch (error) { notice(error.message, true); }
  finally { $("csv").value = ""; }
};
$("recognitionForm").onsubmit = e => {
  e.preventDefault();
  const mode = $("mode").value;
  command("recognize", {
    model: $("model").value, mode,
    targets: mode === "manual" ? [...$("targetRows").children].map(row => [...row.querySelectorAll("input")].map(input => input.value)) : []
  });
};
$("stopRecognition").onclick = () => command("stop-recognition");

let pages = [null], nextPage = null, query = null, historyBusy = false;
let record, frame = 0, count = 0, replayVersion = 0, playing = false, playTimer;

async function loadHistory(nextPages, nextQuery) {
  if (historyBusy) return;
  historyBusy = true;
  $("search").disabled = $("previousPage").disabled = $("nextPage").disabled = true;
  $("historyStatus").textContent = "正在查询…";
  try {
    const params = new URLSearchParams(nextQuery);
    if (nextPages.at(-1)) params.set("before", nextPages.at(-1));
    const reply = await api("/api/history?" + params);
    pages = nextPages; query = nextQuery; nextPage = reply.next;
    $("pageNumber").textContent = "第 " + pages.length + " 页";
    $("historyStatus").textContent = reply.rows.length ? "本页 " + reply.rows.length + " 条" : "没有匹配记录";
    $("historyRows").replaceChildren(...reply.rows.map(row => {
      const tr = document.createElement("tr");
      tr.className = "selectable";
      tr.classList.toggle("selected", row.id === record?.id);
      tr.tabIndex = 0;
      tr.onclick = () => openRecord(row, tr);
      tr.onkeydown = e => { if (e.key === "Enter") openRecord(row, tr); };
      const date = new Date(row.created_utc);
      for (const [main, sub] of [
        ["#" + row.id, Number.isNaN(+date) ? row.created_utc : date.toLocaleString()],
        [mhz(row.center_hz), mhz(row.bandwidth_hz) + " MHz"],
        [row.class_name + " " + (row.confidence * 100).toFixed(1) + "%", row.model_path]
      ]) {
        const cell = tr.insertCell();
        cell.textContent = main;
        const detail = document.createElement("small");
        detail.textContent = sub;
        cell.append(detail);
      }
      return tr;
    }));
  } catch (error) { $("historyStatus").textContent = error.message; }
  finally {
    historyBusy = false;
    $("search").disabled = false;
    $("previousPage").disabled = pages.length <= 1;
    $("nextPage").disabled = nextPage === null;
  }
}
$("historyForm").onsubmit = e => {
  e.preventDefault();
  const values = {};
  for (const id of ["start", "end", "low", "high"]) {
    if ($(id).value) values[id] = id === "start" || id === "end" ? new Date($(id).value).toISOString() : $(id).value;
  }
  loadHistory([null], values);
};
$("previousPage").onclick = () => loadHistory(pages.slice(0, -1), query);
$("nextPage").onclick = () => loadHistory([...pages, nextPage], query);

function haltPlayback() {
  playing = false;
  clearTimeout(playTimer);
  $("play").textContent = "播放";
}

function openRecord(row, element) {
  haltPlayback();
  record = row; frame = count = 0;
  $("play").disabled = $("rewind").disabled = $("timeline").disabled = $("replayPeak").disabled = true;
  $("timeline").value = 0;
  $("download").disabled = false;
  for (const item of $("historyRows").children) item.classList.toggle("selected", item === element);
  replayPlot.data({trace: [], low: 0, high: 1, unit: "dBFS/bin"});
  $("replayEmpty").textContent = "正在读取 IQ…";
  $("playStatus").textContent = "正在读取记录 #" + row.id + "…";
  loadFrame(0, true);
}

async function loadFrame(index, peakView = false) {
  if (!record) return;
  const recordId = record.id, version = ++replayVersion;
  const start = performance.now();
  try {
    const data = await api("/api/history/" + recordId + "/spectrum?frame=" + index + (peakView ? "&view=peak" : ""));
    if (version !== replayVersion) return;
    frame = data.frame; count = data.count;
    replayPlot.data(data);
    if (data.peakView) replayPlot.fit();
    $("timeline").max = Math.max(0, count - 1);
    $("timeline").value = frame;
    $("play").disabled = $("rewind").disabled = $("timeline").disabled = count <= 1;
    $("replayPeak").disabled = false;
    const time = data.peakView ? "整段峰值 · " + data.durationMs.toFixed(3) + " ms" : (frame + 1) + "/" + count + " 帧";
    $("playStatus").textContent = "#" + recordId + " · " + time + " · " + (data.sampleRate / 1000).toLocaleString() + " kS/s";
    if (playing) {
      if (frame >= count - 1) haltPlayback();
      else {
        const stride = Math.min(10, count - 1 - frame);
        const cadence = stride * 10 / +$("speed").value;
        playTimer = setTimeout(() => loadFrame(frame + stride), Math.max(0, cadence - (performance.now() - start)));
      }
    }
  } catch (error) {
    if (version !== replayVersion) return;
    haltPlayback();
    if (!count) $("replayEmpty").textContent = "无法加载 IQ 频谱";
    $("playStatus").textContent = error.message;
  }
}

$("play").onclick = () => {
  if (playing) { haltPlayback(); return; }
  playing = true;
  $("play").textContent = "暂停";
  loadFrame(frame >= count - 1 ? 0 : frame);
};
$("rewind").onclick = () => { haltPlayback(); loadFrame(0); };
$("timeline").oninput = () => { haltPlayback(); loadFrame(+$("timeline").value); };
$("replayPeak").onclick = () => { haltPlayback(); loadFrame(frame, true); };
$("download").onclick = async () => {
  if (!record) return;
  const id = record.id;
  $("download").disabled = true;
  try {
    const response = await api("/api/history/" + id + "/iq.wav", undefined, true);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await response.blob());
    link.download = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") || "")?.[1] || "record-" + id + ".wav";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  } catch (error) { notice(error.message, true); }
  finally { $("download").disabled = !record; }
};

setInterval(poll, 400);
poll();
