"use strict";
const select = id => document.getElementById(id);
const details = document.querySelector("article");
const roles = {airfoil:"Airfoil", mesh2d:"2D mesh", geometry3d:"3D geometry", mesh3d:"3D mesh"};
const links = {result:"Result table", configuration_2d:"2D configuration", configuration_3d:"3D configuration"};
let current;
function bytes(n) {
  if (!Number.isSafeInteger(n) || n < 0) throw new Error("Invalid size");
  return n.toLocaleString("en-US") + " bytes";
}
function field(target, key, text) {
  const label = document.createElement("dt");
  const value = document.createElement("dd");
  label.textContent = key;
  value.textContent = text;
  target.append(label, value);
}
function show(data) {
  if (data.format !== "whisper-cfd-session" || data.version !== 1 ||
      !["2D", "3D"].includes(data.dimension) || !/^[a-f0-9]{64}$/.test(data.sha256)) throw new Error();
  const flow = data.conditions || {};
  const settings = select("conditions");
  const inputs = select("inputs");
  settings.replaceChildren();
  inputs.replaceChildren();
  const number = (n, unit = "") => Number.isFinite(n) ? String(n) + unit : "—";
  for (const [k, v] of [["Solver", flow.solver || "—"], ["Mach", number(flow.mach)],
                         ["Angle of attack", number(flow.alpha_deg, "°")],
                         ["Temperature", number(flow.temperature_k, " K")]]) {
    const group = document.createElement("div");
    field(group, k, v);
    settings.append(group);
  }
  for (const [key, label] of Object.entries(roles)) {
    if (Object.hasOwn(data.inputs, key)) field(inputs, label, bytes(data.inputs[key]));
  }
  if (!inputs.children.length) field(inputs, "Saved inputs", "None");
  select("links").textContent = data.linked.length ?
    data.linked.map(k => Object.hasOwn(links, k) ? links[k] : "Unknown").join(" · ") +
    ". Keep these files with the case." : "No linked configuration or result files.";
  select("size").textContent = "Session · " + bytes(data.bytes);
  select("digest").textContent = "SHA-256 " + data.sha256;
  select("title").textContent = data.dimension + " case review";
  select("notice").textContent = "Saved settings only. Open the session in WHISPER to edit or run it.";
  details.hidden = false;
}
function restore(state) {
  details.hidden = true;
  current = {...state};
  try { show(JSON.parse(state.Text)); }
  catch {
    select("title").textContent = "Case review";
    select("notice").textContent = "This summary is unreadable. Generate a new preview in WHISPER.";
  }
  window.scrollTo(0, state.Scroll);
  return {...current};
}
function snapshot() { return {...current, Scroll: window.scrollY}; }
function freeze() { return snapshot(); }
