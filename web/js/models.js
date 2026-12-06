// The model picker, the header's memory line, and picture models.
import { state } from "./state.js";
import { messageBox, modelSelect, plainError, status } from "./core.js";
import { attachButton } from "./attachments.js";
import { tagsLora, updateLoraPicker } from "./loras.js";

// Short names for people: "mlx-community/DeepSeek-R1-0528-Qwen3-8B-4bit" is
// "DeepSeek R1". Earlier entries win, so a distill is named for its teacher.
const FAMILIES = [
  [/deepseek[-_ ]?r1/i, "DeepSeek R1"], [/deepseek[-_ ]?v3/i, "DeepSeek V3"],
  [/qwen2\.5[-_ ]?coder/i, "Qwen2.5 Coder"], [/qwen3[-_ ]?coder/i, "Qwen3 Coder"],
  [/qwen2\.5[-_ ]?vl/i, "Qwen2.5 VL"], [/qwen3/i, "Qwen3"], [/qwen2\.5/i, "Qwen2.5"],
  [/gemma[-_ ]?3n/i, "Gemma 3n"], [/gemma[-_ ]?3/i, "Gemma 3"], [/gemma[-_ ]?2/i, "Gemma 2"],
  [/llama[-_ ]?3\.3/i, "Llama 3.3"], [/llama[-_ ]?3\.2/i, "Llama 3.2"], [/llama[-_ ]?3\.1/i, "Llama 3.1"],
  [/gpt-oss/i, "gpt-oss"], [/joy[-_ ]?caption/i, "JoyCaption"], [/devstral/i, "Devstral"], [/mistral/i, "Mistral"], [/phi[-_ ]?4/i, "Phi-4"],
  [/falcon[-_ ]?3/i, "Falcon3"], [/nomic-embed/i, "nomic-embed-text"],
  [/flux\.?[-_ ]?2[-_ ]?klein[-_ ]?base/i, "FLUX.2 klein base"], [/flux\.?[-_ ]?2[-_ ]?klein/i, "FLUX.2 klein"],
];
const NOISE = /^(\d+(\.\d+)?[bm]|\d+bit|\d{4}|instruct|it|chat|mlx|gguf|latest|q\d\w*|fp16|bf16)$/i;
export function modelLabel(name) {
  const base = String(name || "").split("/").pop();
  const family = FAMILIES.find(([pattern]) => pattern.test(base));
  if (family) return family[1];
  const words = base.split(/[-_:]/).filter((word) => word && !NOISE.test(word));
  return words.join(" ") || base;
}

// What the last send used, from the helper: the context length it ran
// with, where compaction starts, and (after the reply) the tokens used.

export async function refreshState() {
  const response = await fetch("/api/state");
  const body = await response.json();
  let text = body.large_model
    ? "Kept loaded: " + (isPictureModel(body.large_model) ? pictureLabel(body.large_model) + " (pictures)" : modelLabel(body.large_model))
    : "No large model loaded.";
  if (body.large_model && body.unloads_at && !state.activeRequest) {
    const left = body.unloads_at - Date.now() / 1000;
    if (left > 86400) text += " (pinned by another program)";
    else if (left > 90) text += " · unloads in " + Math.round(left / 60) + " min";
    else text += " · unloads in under a minute";
  }
  if (body.also_loaded) text += " · " + body.also_loaded + " more model" + (body.also_loaded > 1 ? "s" : "") + " in memory";
  if (state.lastContext && state.lastContext.used) {
    text += " · Context used: " + state.lastContext.used.toLocaleString() + " of " + state.lastContext.num_ctx.toLocaleString() +
      " tokens (compacts past " + state.lastContext.threshold.toLocaleString() + ")";
  }
  status.textContent = text;
}

export async function loadModels() {
  let models = [];
  let problem = "";
  try {
    const response = await fetch("/api/tags");
    const body = await response.json();
    models = body.models || [];
    visionModels = body.vision || [];
    captioners = body.captioners || [];
    captionerNotes = body.captioner_notes || [];
    allPictures = body.pictures || [];
    pictureNotes = body.picture_notes || [];
    thinkers = body.thinkers || [];
    fillPictureSizes(body.sizes || {});
    if (!response.ok) problem = plainError(body.error || "Could not list models.");
    else if (models.length === 0 && allPictures.length === 0) problem = "No models downloaded yet. Get any MLX model, for example:  ~/.hikarilm/venv/bin/hf download mlx-community/Qwen2.5-Coder-7B-Instruct-4bit";
  } catch (error) {
    problem = "The helper is not responding.";
  }
  allModels = models;
  fillModels(problem);
}

// Picture models answer a message with a picture. They are listed apart in
// the picker, only in Chat, and never get the chat's context settings.
export let allPictures = [];
export let pictureNotes = [];
const SIZE_NAMES = { square: "Square", portrait: "Portrait", landscape: "Landscape", wide: "Wide", small: "Small square" };
export const pictureSize = document.querySelector("#picture-size");
export const pictureSeed = document.querySelector("#picture-seed");
export const pictureSteps = document.querySelector("#picture-steps");
export const pictureToggle = document.querySelector("#picture-toggle");
export const isPictureModel = (value) => allPictures.some((item) => item.id === value);
export const pictureLabel = (id) => allPictures.find((item) => item.id === id)?.label || modelLabel(id.replace(/^(sd|remote):/, ""));

function fillPictureSizes(sizes) {
  if (pictureSize.options.length || !Object.keys(sizes).length) return;
  for (const [key, [width, height]] of Object.entries(sizes)) {
    pictureSize.append(new Option((SIZE_NAMES[key] || key) + ", " + width + " × " + height, key));
  }
}

function setPictureOptions(open) {
  document.querySelector("#picture-options").hidden = !open;
  pictureToggle.setAttribute("aria-expanded", String(open));
}

export function updatePictureMode() {
  const on = isPictureModel(modelSelect.value);
  pictureToggle.hidden = !on;
  if (!on) {
    setPictureOptions(false);
    clearRewrite();
  }
  attachButton.title = on ? "Attach a reference picture" : "Attach text or code files";
  document.querySelector("#picture-warning").hidden = !on;
  messageBox.placeholder = on ? "Describe the picture" : "Message";
  updateLoraPicker(on ? allPictures.find((item) => item.id === modelSelect.value)?.variant : "");
  updateChangeNote();
}

// After a picture, a message that reads like a change ("add a sunset to the background")
// changes that picture rather than drawing a new one. The note says which it will do,
// and its button turns it the other way for this message.
const CHANGE = /^\s*(?:(?:please|now|then|ok|okay|can you|could you)[\s,]+)*(?:add|remove|delete|erase|change|make|replace|put|turn|give|take|move|swap|recolou?r|fix|keep|set|place|zoom|crop|brighten|darken|lighten|edit)\b|\b(?:background|foreground|instead)\b/i;
export const looksLikeChange = (text) => CHANGE.test(text);

function lastPicture() {
  const last = state.messages[state.messages.length - 1];
  return last?.role === "assistant" && last.picture?.id ? last : null;
}

export function changeTarget() {
  const last = lastPicture();
  if (!last || !isPictureModel(modelSelect.value) || inCodeView()) return null;
  const choice = state.changeChoice || (looksLikeChange(messageBox.value) ? "change" : "new");
  return choice === "change" ? last : null;
}

export function updateChangeNote() {
  const note = document.querySelector("#change-note");
  const showing = Boolean(lastPicture() && isPictureModel(modelSelect.value) && !inCodeView());
  note.hidden = !showing;
  const changing = Boolean(changeTarget());
  if (showing) {
    document.querySelector("#change-text").textContent = changing ? "Changes the picture above." : "Draws a new picture.";
    document.querySelector("#change-toggle").textContent = changing ? "Draw a new one instead" : "Change the picture above instead";
  }
  // A change is said in the user's own words; only a new picture is rewritten.
  const rewriteButton = document.querySelector("#picture-rewrite");
  const tagged = tagsLora();
  rewriteButton.hidden = !isPictureModel(modelSelect.value) || changing ||
    !(tagged || rewriteModel() || (state.attached.some((file) => file.image) && visionModel()));
  rewriteButton.textContent = tagged ? "Make tags" : "Rewrite";
  const writer = tagged ? taggerModel() : rewriteModel() || visionModel();
  if (tagged) rewriteButton.title = writer ? "Have " + modelLabel(writer) + " turn the prompt into tags for " + tagged.label +
    ", to read and edit before drawing. Settings, Make tags with, picks the model." : tagged.label + " draws from tags: pick a model under Settings, Make tags with.";
  else if (writer) rewriteButton.title = "Have " + modelLabel(writer) + " rewrite the prompt into how things look, to read and edit before drawing. Settings, Rewrite prompts with, picks the model.";
}

// The chat model that rewrites picture prompts, or "" when Settings turned it off or
// none fits. Models that think before every answer (R1) never do: a short
// prompt would wait on pages of reasoning. Settings offers the rest, general models
// first; a coder only rewrites when chosen there, since it knows code, not how a
// character or a place looks.
export const REWRITE_KEY = "hikarilm-rewrite";
let thinkers = [];
const general = (name) => codeRank(name) === 2;
export const rewriters = () => allModels.filter((name) => !thinkers.includes(name))
  .sort((a, b) => Number(general(b)) - Number(general(a)));
export function rewriteModel() {
  const chosen = localStorage.getItem(REWRITE_KEY);
  if (chosen === "off") return "";
  const choices = rewriters();
  if (chosen && choices.includes(chosen)) return chosen;
  return choices.find(general) || "";
}

// The model that turns a prompt into booru tags, for LoRAs trained on tags: the user's own
// tagger, chosen under Settings, Make tags with, or "" for none. Never a default.
export const TAGGER_KEY = "hikarilm-tagger";
export function taggerModel() {
  const chosen = localStorage.getItem(TAGGER_KEY);
  return chosen && rewriters().includes(chosen) ? chosen : "";
}

// A rewrite waiting in the box: { request, writer }, or asIs when the user took their
// own words back. The next send draws the box as it is.
export function clearRewrite() {
  state.rewrite = null;
  document.querySelector("#rewrite-note").hidden = true;
}

// The picker shows every chat model in Chat. In the code editor it shows
// only text-only models, with coder models first, because the editor has
// no pictures or PDFs to read.
let allModels = [];
let modelProblem = "";
export const CODE_MODEL_KEY = "hikarilm-model-code";
export const inCodeView = () => document.body.classList.contains("view-files");
// Models that can read pictures, as the helper found them (a vision part in
// their config). A picture goes to the picked model if it can see; otherwise to
// the reader chosen in Settings, or the first one.
let visionModels = [];
export const READER_KEY = "hikarilm-reader";
export const isVision = (name) => visionModels.includes(name);
// Captioners (JoyCaption) read pictures but never chat, so they are not in the model list:
// they are offered here only, after the chat models that can see.
export let captioners = [];
export let captionerNotes = [];
export const readers = () => [...allModels.filter(isVision), ...captioners];
export function visionModel() {
  if (isVision(modelSelect.value)) return modelSelect.value;
  const chosen = localStorage.getItem(READER_KEY);
  if (chosen && ((isVision(chosen) && allModels.includes(chosen)) || captioners.includes(chosen))) return chosen;
  return readers()[0] || "";
}
export const codeRank = (name) => (/qwen.*coder|coder.*qwen/i.test(name) ? 0 : /code|devstral/i.test(name) ? 1 : 2);

export const SETUP_PICTURES = "__setup_pictures";

export function modelsForView() {
  if (!inCodeView()) return allModels;
  return allModels
    .filter((name) => !isVision(name))
    .map((name, index) => ({ name, index }))
    .sort((a, b) => codeRank(a.name) - codeRank(b.name) || a.index - b.index)
    .map((item) => item.name);
}

export function fillModels(problem = modelProblem) {
  modelProblem = problem;
  const models = modelsForView();
  const pictures = inCodeView() ? [] : allPictures;
  modelSelect.replaceChildren();
  if (models.length === 0 && pictures.length === 0) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = allModels.length ? "No text-only model" : "No model selected";
    modelSelect.append(option);
    modelSelect.disabled = true;
    status.textContent = problem || (allModels.length
      ? "The code editor needs a text-only model, and the installed ones also read pictures."
      : "");
    updatePictureMode();
    return;
  }
  const saved = localStorage.getItem(inCodeView() ? CODE_MODEL_KEY : "hikarilm-model");
  const group = (label) => {
    const element = document.createElement("optgroup");
    element.label = label;
    modelSelect.append(element);
    return element;
  };
  const grouped = pictures.length || !inCodeView();
  const chatPlace = grouped && models.length ? group("Chat") : modelSelect;
  // Two installed models with the same short name keep their full names, so both can be told apart.
  const labels = models.map(modelLabel);
  models.forEach((name, index) => {
    const twin = labels.indexOf(labels[index]) !== labels.lastIndexOf(labels[index]);
    chatPlace.append(new Option(twin ? name.split("/").pop() : labels[index], name));
  });
  if (pictures.length) {
    const picturePlace = group("Make pictures");
    for (const item of pictures) picturePlace.append(new Option(item.label, item.id));
  } else if (!inCodeView()) {
    group("Make pictures").append(new Option("Get a picture model…", SETUP_PICTURES));
  }
  const values = [...models, ...pictures.map((item) => item.id)];
  modelSelect.value = values.includes(saved) ? saved : values[0];
  modelSelect.disabled = Boolean(state.activeRequest);
  updatePictureMode();
  refreshState();
}

// Listeners and first steps, run by main.js once every part is loaded.
export function start() {
  // Models leave memory on their own, so the header asks again now and then.
  setInterval(() => {
    if (document.visibilityState === "visible" && !state.activeRequest) refreshState().catch(() => {});
  }, 30000);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && !state.activeRequest) refreshState().catch(() => {});
  });
  pictureToggle.addEventListener("click", () => setPictureOptions(document.querySelector("#picture-options").hidden));
  document.querySelector("#picture-lora").addEventListener("change", updateChangeNote);
}
