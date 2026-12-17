const byId = (id) => document.getElementById(id);
const runSelect = byId("run");
const jointSelect = byId("joint");
const passSelect = byId("pass");
const workspace = byId("workspace");
const notice = byId("notice");
const retry = byId("retry");
const controls = [runSelect, jointSelect, passSelect, byId("replay"), byId("refresh"), retry];
const alerts = new Set(["review", "inspect", "priority_inspection"]);
const branches = ["sensor", "vision"];
let runs = [];
let joints = [];
let events = [];
let busy = false;

function element(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function words(value) {
  return (value ?? "Unknown").replaceAll("_", " ");
}

function label(value) {
  const text = words(value);
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function time(value) {
  return value ? `${value.slice(0, 19).replace("T", " ")} UTC` : "No capture";
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, { ...options, signal: AbortSignal.timeout(8000) });
  } catch {
    throw new Error("The local API is unavailable. Start it and retry.");
  }
  if (!response.ok) {
    if (response.status === 503) throw new Error("The local API or storage is unavailable. Retry when it is ready.");
    const payload = await response.json().catch(() => null);
    throw new Error(payload?.error ?? `Request failed (HTTP ${response.status}).`);
  }
  return response.json();
}

async function action(work) {
  if (busy) return;
  busy = true;
  controls.forEach((control) => { control.disabled = true; });
  notice.removeAttribute("data-error");
  notice.textContent = "Loading…";
  retry.hidden = true;
  try {
    notice.textContent = (await work()) ?? "";
  } catch (error) {
    workspace.hidden = true;
    notice.dataset.error = "";
    notice.textContent = error.message;
    retry.hidden = false;
  } finally {
    busy = false;
    controls.forEach((control) => { control.disabled = false; });
  }
}

function options(select, rows, preferred) {
  select.replaceChildren(...rows.map(([value, text]) => new Option(text, value)));
  if (rows.some(([value]) => value === preferred)) select.value = preferred;
}

function jointKey(joint) {
  return JSON.stringify(joint);
}

async function loadRuns(preferred = runSelect.value) {
  workspace.hidden = true;
  ({ runs } = await request("/api/runs"));
  options(runSelect, runs.map((run) => [run.run_key, `${run.run_id} · ${run.dataset_id} · ${label(run.origin)}`]), preferred);
  if (!runs.length) return "No saved runs. Replay the synthetic demo to get started.";
  await loadJoints();
}

async function loadJoints() {
  const runKey = runSelect.value;
  ({ joints } = await request(`/api/runs/${encodeURIComponent(runKey)}/joints`));
  options(jointSelect, [
    ["all", "All joints"],
    ...joints.map(({ joint_id }) => [jointKey(joint_id), joint_id ?? "Unknown joint"]),
  ], jointSelect.value);
  return loadEvents();
}

async function loadEvents() {
  const query = new URLSearchParams({ limit: "100" });
  if (jointSelect.value === jointKey(null)) {
    query.set("unknown_joint", "true");
  } else if (jointSelect.value !== "all") {
    query.set("joint", JSON.parse(jointSelect.value));
  }
  events = [];
  const path = `/api/runs/${encodeURIComponent(runSelect.value)}/events`;
  let cursor;
  do {
    const page = await request(`${path}?${query}`);
    events.push(...page.events);
    cursor = page.next_cursor;
    if (cursor) query.set("after", cursor);
  } while (cursor);

  workspace.hidden = !events.length;
  if (!events.length) return "No saved passes for this selection.";
  options(passSelect, [...events].reverse().map((event) => [
    event.event_id, `${event.pass_id} · ${time(event.evaluated_at)}`,
  ]));
  await loadPass(passSelect.value);
}

function branchSummary(branch) {
  return `${label(branch.availability)} · ${time(branch.reading?.captured_at)} · Quality: ${words(branch.reading?.quality)}`;
}

function reasonText(reasons) {
  return reasons.map(label).join(" · ");
}

function renderAlerts(selected) {
  const list = byId("alerts");
  list.replaceChildren();
  for (const event of [...events].reverse().filter((row) => alerts.has(row.status))) {
    const row = element("article");
    row.className = "entry";
    if (event.event_id === selected) row.setAttribute("aria-current", "true");
    const open = element("button", `${label(event.status)} · ${event.pass_id}`);
    open.type = "button";
    open.addEventListener("click", () => action(async () => {
      await loadPass(event.event_id);
      byId("condition").focus();
    }));
    row.append(open, element("p", `${time(event.evaluated_at)} · ${event.joint_id ?? "Unknown joint"}`),
      element("p", reasonText(event.reasons)));
    for (const name of branches) row.append(element("p", `${label(name)}: ${branchSummary(event[name])}`));
    list.append(row);
  }
  if (!list.childElementCount) list.append(element("p", "No alerts in this selection."));
}

function renderHistory(selected) {
  const history = byId("history");
  history.replaceChildren();
  for (const event of events) {
    const row = element("article");
    row.className = "entry";
    if (event.event_id === selected) row.setAttribute("aria-current", "true");
    const { reading, availability } = event.sensor;
    const evidence = reading?.evidence;
    row.append(element("strong", `${event.pass_id} · ${event.joint_id ?? "Unknown joint"}`),
      element("p", time(reading?.aligned_at ?? event.evaluated_at)));
    if (availability !== "available" || !evidence) {
      row.append(element("p", `${label(availability)} · no usable sensor reading`));
    } else if (evidence.kind === "vibration_anomaly") {
      const meter = element("meter");
      meter.min = 0;
      meter.max = 1;
      meter.value = evidence.score;
      meter.setAttribute("aria-label", "Vibration anomaly score");
      row.append(element("p", `Vibration anomaly: ${evidence.score} / 1`), meter);
    } else {
      const confidence = evidence.probabilities?.[evidence.state];
      const percentage = confidence == null ? "" : ` · ${(confidence * 100).toFixed(0)}%`;
      row.append(element("p", `Operating state: ${label(evidence.state)}${percentage}`));
    }
    history.append(row);
  }
}

function renderPhoto(event) {
  const panel = byId("photo");
  const { reading, availability } = event.vision;
  panel.replaceChildren(element("p", branchSummary(event.vision)));
  const detections = reading?.evidence?.detections;
  if (detections?.length) {
    const list = element("ul");
    list.append(...detections.map((d) => element("li", `${label(d.label)} · ${(d.confidence * 100).toFixed(0)}%`)));
    panel.append(list);
  } else if (availability === "available" && detections?.length === 0) {
    panel.append(element("p", "No crack detected."));
  }
  if (!reading?.evidence_ref) {
    panel.append(element("p", "No saved photo for this pass."));
    return;
  }
  const frame = element("div");
  frame.className = "frame";
  const image = element("img");
  image.alt = `Saved belt evidence for ${event.pass_id}`;
  image.addEventListener("error", () => frame.replaceWith(element("p", "Saved photo unavailable.")), { once: true });
  image.addEventListener("load", () => {
    if (availability !== "available") return;
    for (const detection of detections ?? []) {
      const [left, top, right, bottom] = detection.box;
      const box = element("span");
      box.className = "box";
      box.setAttribute("aria-hidden", "true");
      Object.assign(box.style, { left: `${left * 100}%`, top: `${top * 100}%`,
        width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%` });
      frame.append(box);
    }
  }, { once: true });
  frame.append(image);
  panel.append(frame);
  image.src = `/api/events/${encodeURIComponent(event.event_id)}/evidence/vision`;
}

async function loadPass(id) {
  const event = await request(`/api/events/${encodeURIComponent(id)}`);
  passSelect.value = id;
  byId("context").textContent = `${label(event.origin)} · ${event.run_id} · ${event.joint_id ?? "Unknown joint"} · ${event.pass_id}`;
  byId("condition").textContent = label(event.status);
  byId("availability").textContent = `${label(event.data_status)} data`;
  byId("decision").dataset.state = event.data_status;
  byId("reasons").replaceChildren(...event.reasons.map((reason) => element("li", label(reason))));
  const metadata = [["Evaluated", time(event.evaluated_at)]];
  for (const name of branches) {
    const branch = event[name];
    const provenance = branch.reading ? ` · ${branch.reading.source_id} · ${branch.reading.model_version}` : "";
    metadata.push([label(name), branchSummary(branch) + provenance]);
    const reading = branch.reading;
    if (reading?.evidence_ref) metadata.push([`${label(name)} evidence`, reading.evidence_ref]);
    if (reading?.clock_provenance) {
      const clock = reading.clock_provenance;
      metadata.push([`${label(name)} capture`,
        `${reading.captured_at} · ${clock.clock_domain} · offset ${clock.offset_ms} ms`]);
    }
    if (branch.reason) metadata.push([`${label(name)} reason`, branch.reason]);
  }
  if (event.previous_sensor) metadata.push(["Prior sensor evidence", time(event.previous_sensor.captured_at)]);
  byId("metadata").replaceChildren(...metadata.flatMap(([key, value]) => [element("dt", key), element("dd", value)]));
  renderAlerts(id);
  renderHistory(id);
  renderPhoto(event);
}

byId("refresh").addEventListener("click", () => action(() => loadRuns()));
retry.addEventListener("click", () => action(() => loadRuns()));
runSelect.addEventListener("change", () => action(loadJoints));
jointSelect.addEventListener("change", () => action(loadEvents));
passSelect.addEventListener("change", () => action(() => loadPass(passSelect.value)));
byId("replay").addEventListener("click", () => action(async () => {
  const records = await request("/dashboard/demo.json");
  const result = await request("/api/samples", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(records),
  });
  const { runs: saved } = await request("/api/runs");
  const demo = saved.find((run) => run.origin === records[0].origin
    && run.dataset_id === records[0].dataset_id && run.run_id === records[0].run_id);
  await loadRuns(demo?.run_key);
  const { inserted, unchanged } = result.storage;
  return `Replay complete. ${inserted} new passes and ${unchanged} already saved.`;
}));

action(() => loadRuns());
