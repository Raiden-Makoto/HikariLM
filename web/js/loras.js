// LoRAs: the list in Settings, added by their Hugging Face repo, and the picker in Options,
// which shows only while the picture model is FLUX.2 klein base 4B.
import { plainError } from "./core.js";
import { copyButton } from "./copy.js";

const BASE_4B = "flux2-klein-base-4b";
const CHOSEN_KEY = "hikarilm-lora";
const STRENGTH_KEY = "hikarilm-lora-strength";
let loras = [];
let variant = "";

const picker = () => document.querySelector("#picture-lora");
const strengthBox = () => document.querySelector("#lora-strength");
export const findLora = (id) => loras.find((item) => item.id === id && item.ready) || null;

function megabytes(bytes) {
  return bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + " GB" : Math.max(1, Math.round(bytes / 1e6)) + " MB";
}

export async function loadLoras() {
  try {
    loras = (await (await fetch("/api/loras")).json()).loras || [];
  } catch (error) {
    return;
  }
  fillPicker();
  showList();
}

function fillPicker() {
  const ready = loras.filter((item) => item.ready);
  const chosen = localStorage.getItem(CHOSEN_KEY) || "";
  picker().replaceChildren(new Option("None", ""), ...ready.map((item) => new Option(item.label, item.id)));
  picker().value = ready.some((item) => item.id === chosen) ? chosen : "";
  strengthBox().value = localStorage.getItem(STRENGTH_KEY) || "1";
  updateLoraPicker(variant);
}

// Called by models.js whenever the model changes, with the picture model's variant ("" for a chat model).
export function updateLoraPicker(next) {
  variant = next || "";
  const anyReady = loras.some((item) => item.ready);
  const onBase = variant === BASE_4B;
  const chosen = onBase ? findLora(picker().value) : null;
  document.querySelector("#lora-field").hidden = !(onBase && anyReady);
  document.querySelector("#strength-field").hidden = !chosen;
  document.querySelector("#lora-off").hidden = !(variant && !onBase && anyReady);
  const toggle = document.querySelector("#picture-toggle");
  toggle.textContent = chosen ? "Options · LoRA" : "Options";
  toggle.title = chosen ? "Drawing with the LoRA " + chosen.label : "";
}

function strength() {
  const value = Number(strengthBox().value);
  return value > 0 && value <= 2 ? Math.round(value * 100) / 100 : 1;
}

// The LoRA picked in Options when it was trained on booru tags, so Rewrite makes tags for it.
export function tagsLora() {
  const chosen = variant === BASE_4B ? findLora(picker().value) : null;
  return chosen?.tags ? chosen : null;
}

// What a new picture asks for: the LoRA picked in Options, when the model is the base 4B.
export function loraRequest() {
  const chosen = variant === BASE_4B ? findLora(picker().value) : null;
  return chosen ? { lora: chosen.id, lora_strength: strength() } : {};
}

// --- Settings -------------------------------------------------------------------

function commandLine(command) {
  const line = document.createElement("div");
  line.className = "lora-command";
  const code = document.createElement("code");
  code.textContent = command;
  line.append(code, copyButton(() => command, code));
  return line;
}

function paragraph(text, className = "") {
  const element = document.createElement("p");
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function loraItem(item) {
  const box = document.createElement("li");
  box.className = "lora-item" + (item.ready ? " ready" : "");
  const head = document.createElement("div");
  head.className = "lora-head";
  const name = document.createElement("strong");
  name.textContent = item.local ? item.label : item.repo;
  const size = document.createElement("span");
  size.textContent = item.size ? megabytes(item.size) : "";
  head.append(name, size);
  box.append(head, paragraph(item.local ? "From this Mac, kept in ~/.hikarilm/loras/" + item.file : item.file, "lora-file"));
  if (item.error) box.append(paragraph(item.error, "lora-bad"));
  else if (item.ready) box.append(paragraph((item.local ? "Ready. " : "Downloaded and ready. ") + "Pick it under Options when drawing with FLUX.2 klein base 4B."));
  else box.append(paragraph("Not downloaded yet. In Terminal:"), commandLine(item.command));
  if (item.note) box.append(paragraph(item.note, "note"));
  const trigger = document.createElement("label");
  trigger.className = "lora-trigger";
  const triggerName = document.createElement("span");
  triggerName.textContent = "Trigger word";
  const input = document.createElement("input");
  input.className = "lora-input";
  input.value = item.trigger;
  input.placeholder = "None needed";
  input.maxLength = 100;
  input.title = "Put in front of every prompt drawn with this LoRA, unless the prompt has it already. Leave it empty " +
    "for a LoRA that needs none: many style LoRAs work without one.";
  input.addEventListener("change", () => saveTrigger(item, input));
  trigger.append(triggerName, input);
  const tags = document.createElement("label");
  tags.className = "lora-tags";
  const tagsBox = document.createElement("input");
  tagsBox.type = "checkbox";
  tagsBox.className = "lora-input";
  tagsBox.checked = Boolean(item.tags);
  tagsBox.addEventListener("change", () => saveTags(item, tagsBox));
  const tagsName = document.createElement("span");
  tagsName.textContent = "Prompt with tags";
  tagsName.title = "For a LoRA trained on booru tags (1girl, blue_hair…): Make tags, by Options, turns your sentence " +
    "into tags with the model under Make tags with.";
  tags.append(tagsBox, tagsName);
  const actions = document.createElement("div");
  actions.className = "lora-actions";
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "choice";
  remove.textContent = "Remove";
  remove.title = item.local ? "Take it off the list and delete its copy in ~/.hikarilm/loras. The file you added it from stays where it is."
    : "Take it off the list. The download stays in the Hugging Face cache.";
  remove.addEventListener("click", () => removeLora(item));
  actions.append(remove);
  box.append(trigger, tags, actions);
  return box;
}

function showList() {
  document.querySelector("#lora-list").replaceChildren(...loras.map(loraItem));
  document.querySelector("#lora-empty").hidden = loras.length > 0;
  document.querySelector("#lora-again").hidden = !loras.some((item) => !item.ready && !item.error);
}

async function post(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(answer.error || "The helper could not do that.");
  return answer;
}

async function saveTrigger(item, input) {
  try {
    const answer = await post("/api/loras/trigger", { id: item.id, trigger: input.value });
    item.trigger = answer.lora.trigger;
    input.value = item.trigger;
  } catch (error) {
    input.value = item.trigger;
    document.querySelector("#lora-found").replaceChildren(paragraph(plainError(error.message), "lora-bad"));
  }
}

async function saveTags(item, box) {
  try {
    const answer = await post("/api/loras/tags", { id: item.id, tags: box.checked });
    item.tags = answer.lora.tags;
  } catch (error) {
    document.querySelector("#lora-found").replaceChildren(paragraph(plainError(error.message), "lora-bad"));
  }
  box.checked = Boolean(item.tags);
  picker().dispatchEvent(new Event("change"));
}

async function removeLora(item) {
  try {
    await post("/api/loras/remove", { id: item.id });
  } catch (error) {}
  if (localStorage.getItem(CHOSEN_KEY) === item.id) localStorage.removeItem(CHOSEN_KEY);
  await loadLoras();
}

// Look a repo up and show what it holds, with Add, or why it cannot be drawn.
async function lookUp(text) {
  const found = document.querySelector("#lora-found");
  found.replaceChildren(paragraph("Looking up " + text + " on Hugging Face…"));
  let answer;
  try {
    answer = await post("/api/loras", { repo: text });
  } catch (error) {
    found.replaceChildren(paragraph(plainError(error.message), "lora-bad"));
    return;
  }
  const lora = answer.found;
  const head = document.createElement("div");
  head.className = "lora-head";
  const name = document.createElement("strong");
  name.textContent = lora.repo;
  const size = document.createElement("span");
  size.textContent = megabytes(lora.size);
  head.append(name, size);
  const parts = [head];
  if (lora.files.length > 1) {
    const select = document.createElement("select");
    select.setAttribute("aria-label", "File in the repo");
    for (const file of lora.files) select.append(new Option(file.name + " (" + megabytes(file.size) + ")", file.name));
    select.value = lora.file;
    select.addEventListener("change", () => lookUp(lora.repo + ":" + select.value));
    parts.push(paragraph("It has " + lora.files.length + " files. This one is the LoRA; pick another if its page says so."), select);
  } else {
    parts.push(paragraph(lora.file, "lora-file"));
  }
  if (lora.error) {
    parts.push(paragraph(lora.error, "lora-bad"));
  } else {
    parts.push(paragraph(lora.trigger ? "Trigger word: " + lora.trigger + ". It goes in front of your prompt." :
      "Its page names no trigger word, and many LoRAs need none. If it does have one, add it after."));
    if (lora.note) parts.push(paragraph(lora.note, "note"));
    if (lora.gated) parts.push(paragraph("Its makers ask you to accept their terms on its Hugging Face page first, and to sign in with  ~/.hikarilm/venv/bin/hf auth login.", "note"));
    const actions = document.createElement("div");
    actions.className = "lora-actions";
    const add = document.createElement("button");
    add.type = "button";
    add.className = "choice";
    add.textContent = "Add";
    add.addEventListener("click", () => {
      add.disabled = true;
      add.textContent = "Adding…";
      addLora(lora.id);
    });
    actions.append(add);
    parts.push(actions);
  }
  found.replaceChildren(...parts);
}

async function addLora(id) {
  const found = document.querySelector("#lora-found");
  try {
    const answer = await post("/api/loras", { repo: id, add: true });
    loras = answer.loras || loras;
  } catch (error) {
    found.replaceChildren(paragraph(plainError(error.message), "lora-bad"));
    return;
  }
  document.querySelector("#lora-repo").value = "";
  const added = loras.find((item) => item.id === id);
  found.replaceChildren(paragraph(added?.ready ? "Added, and already downloaded."
    : "Added. Download it with the command in the list; it is ready once the download is done."));
  fillPicker();
  showList();
}

// --- a LoRA file from this Mac --------------------------------------------------------
// It can be anywhere, so the dialog browses any folder and searches the whole Mac
// (Spotlight). Only folders and .safetensors files are listed; the helper checks the
// file's header and copies it into ~/.hikarilm/loras before it is kept.

const dialog = () => document.querySelector("#lora-dialog");
const fileList = () => document.querySelector("#lora-files");
const pickNote = () => document.querySelector("#lora-pick-note");
let here = "";
let searchTimer = null;
let searchTurn = 0;

function row(content, act) {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.append(...content);
  button.addEventListener("click", () => act(button));
  item.append(button);
  return item;
}

const span = (text, className) => {
  const element = document.createElement("span");
  element.className = className;
  element.textContent = text;
  return element;
};

function fileRow(file, showWhere) {
  const name = span(file.name, "name");
  if (showWhere) name.append(span(file.path.slice(0, file.path.length - file.name.length - 1), "where"));
  return row([name, span(megabytes(file.size), "size")], (button) => pickFile(file, button));
}

async function browseTo(path) {
  // Browsing and searching share one turn: only the newest list is shown.
  const turn = ++searchTurn;
  pickNote().textContent = "";
  let body;
  try {
    body = await (await fetch("/api/loras/browse?" + new URLSearchParams({ path }))).json();
  } catch (error) {
    if (turn === searchTurn) pickNote().textContent = "Could not reach the helper.";
    return;
  }
  if (turn !== searchTurn) return;
  if (body.error) {
    pickNote().textContent = plainError(body.error);
    return;
  }
  here = body.path;
  document.querySelector("#lora-path").textContent = body.path;
  const rows = [];
  if (body.parent) rows.push(row([span("↑  Up one folder", "name")], () => browseTo(body.parent)));
  for (const folder of body.folders) rows.push(row([span("📁 " + folder, "name")], () => browseTo(body.path.replace(/\/$/, "") + "/" + folder)));
  for (const file of body.files) rows.push(fileRow(file, false));
  fileList().replaceChildren(...rows);
  pickNote().textContent = body.files.length ? "" : "No .safetensors files in this folder.";
}

async function searchMac(text) {
  const turn = ++searchTurn;
  pickNote().textContent = text ? "Searching this Mac for “" + text + "”…" : "Looking for every .safetensors on this Mac…";
  let body;
  try {
    body = await (await fetch("/api/loras/search?" + new URLSearchParams({ q: text }))).json();
  } catch (error) {
    pickNote().textContent = "Could not reach the helper.";
    return;
  }
  if (turn !== searchTurn) return;
  document.querySelector("#lora-path").textContent = text ? "On this Mac, named like “" + text + "”" : "Every .safetensors on this Mac";
  fileList().replaceChildren(...(body.files || []).map((file) => fileRow(file, true)));
  pickNote().textContent = !(body.files || []).length ? "None found." :
    (body.cut ? "The newest " + body.files.length + " are shown; type more of the name to narrow it." : "");
}

async function pickFile(file, button) {
  for (const other of fileList().querySelectorAll("button")) other.removeAttribute("aria-current");
  button.setAttribute("aria-current", "true");
  pickNote().textContent = "Checking " + file.name + "…";
  let found;
  try {
    found = (await post("/api/loras/local", { path: file.path })).found;
  } catch (error) {
    pickNote().textContent = plainError(error.message);
    return;
  }
  if (found.error) {
    pickNote().textContent = file.name + ": " + found.error;
    return;
  }
  const add = document.createElement("button");
  add.type = "button";
  add.className = "choice";
  add.textContent = "Add";
  add.addEventListener("click", async () => {
    add.disabled = true;
    add.textContent = "Copying…";
    try {
      const answer = await post("/api/loras/local", { path: file.path, add: true });
      loras = answer.loras || loras;
    } catch (error) {
      pickNote().textContent = plainError(error.message);
      return;
    }
    fillPicker();
    showList();
    dialog().close();
    document.querySelector("#lora-found").replaceChildren(paragraph("Added " + file.name + ". It is ready to pick under Options."));
  });
  pickNote().replaceChildren(file.name + " is a LoRA for FLUX.2 klein base 4B (" + megabytes(found.size) + ")" +
    (found.trigger ? ", trigger word " + found.trigger + ". " : ", with no trigger word saved in it. "), add);
}

function openLoraDialog() {
  document.querySelector("#lora-search").value = "";
  dialog().showModal();
  browseTo(here || "~");
}

// Listeners and first steps, run by main.js once every part is loaded.
export function start() {
  document.querySelector("#lora-local").addEventListener("click", openLoraDialog);
  document.querySelector("#close-lora-dialog").addEventListener("click", () => dialog().close());
  document.querySelector("#lora-home").addEventListener("click", () => {
    document.querySelector("#lora-search").value = "";
    browseTo("~");
  });
  document.querySelector("#lora-everywhere").addEventListener("click", () => searchMac(""));
  document.querySelector("#lora-search").addEventListener("input", (event) => {
    clearTimeout(searchTimer);
    const text = event.target.value.trim();
    if (/^[~/]/.test(text)) return;
    searchTimer = setTimeout(() => (text.length >= 2 ? searchMac(text) : browseTo(here || "~")), 300);
  });
  document.querySelector("#lora-search").addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    const text = event.target.value.trim();
    if (/^[~/]/.test(text)) browseTo(text);
    else if (text) searchMac(text);
  });
  document.querySelector("#lora-add").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = document.querySelector("#lora-repo").value.trim();
    if (text) lookUp(text);
  });
  document.querySelector("#lora-check").addEventListener("click", loadLoras);
  document.querySelector("#open-settings").addEventListener("click", loadLoras);
  document.querySelector("#picture-toggle").addEventListener("click", loadLoras);
  picker().addEventListener("change", () => {
    localStorage.setItem(CHOSEN_KEY, picker().value);
    updateLoraPicker(variant);
  });
  strengthBox().addEventListener("change", () => {
    strengthBox().value = String(strength());
    localStorage.setItem(STRENGTH_KEY, strengthBox().value);
  });
  loadLoras();
}
