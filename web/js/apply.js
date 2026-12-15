// Merge a reply’s code into an editor draft for review before saving.
import { state } from "./state.js";
import { isMac, modKeys, modelSelect, plainError, status } from "./core.js";
import { discardOk, editor, editorText, fileNote, hasEdits, loadEditor, previewShown, refreshFileButtons, showPreview } from "./files.js";
import { saveOpenFile, showEditorFile } from "./file-actions.js";
import { closeFile } from "./folder-view.js";
import { modelLabel, refreshState } from "./models.js";
import { setBusy } from "./turns.js";
import { applyPrompt, applyTarget, fileFromReply, isMarker, mergeEdit, resolvePath } from "./edit-blocks.js";

const reviewBox = document.querySelector("#review");
const reviewText = document.querySelector("#review-text");
const acceptButton = document.querySelector("#review-accept");
const rejectButton = document.querySelector("#review-reject");
let applying = false;

// Each Apply shows only where applyTarget says the block belongs, which can change as
// files open and the file list loads.
export function syncApplyButtons() {
  const place = {
    files: state.allFiles || [], folderName: state.folderName || "",
    root: state.source?.kind === "helper" ? state.source.root : "",
  };
  for (const button of document.querySelectorAll(".code-apply")) {
    const target = applyTarget({ lang: button.dataset.lang || "", path: button.dataset.path || "" },
      button.question, place);
    button.dataset.target = target;
    button.hidden = !target;
    if (target) button.title = "Put this into " + target + ", to accept or reject change by change";
  }
  for (const all of document.querySelectorAll(".apply-all")) {
    const blocks = applicable(all.answer);
    const files = new Set(blocks.map((block) => block.path)).size;
    all.hidden = blocks.length < 2;
    all.textContent = files > 1 ? "Apply all, " + files + " files" : "Apply all " + blocks.length + " changes";
  }
}

// The blocks of a reply that Apply would put somewhere, in the order they come.
function applicable(answer) {
  return [...answer.querySelectorAll(".code-apply")].filter((button) => !button.hidden)
    .map((button) => ({ code: button.closest(".code-block").querySelector("code").textContent, path: button.dataset.target, source: state.source }));
}

// Apply all: a reply's blocks go in one after another, each reviewed as Apply does. When a
// file's changes are decided, "Save and next" saves it (nothing is written before) and puts
// the next block in, so a change across several files is gone through file by file.
let queue = [];
const nextButton = document.createElement("button");
nextButton.type = "button";
nextButton.className = "choice apply-next";
nextButton.addEventListener("click", async () => {
  const next = queue[0];
  if (!next || next.source !== state.source || applying || state.saving || state.activeRequest || editor?.changesLeft()) return;
  const target = next.path;
  if (hasEdits() && target !== state.openPath) {
    await saveOpenFile();
    if (hasEdits() || queue[0] !== next || next.source !== state.source) return;
  }
  queue.shift();
  await applyQueued(next);
});

// One block, from its own Apply: whatever Apply all was going through is dropped.
export function applyOne(code, path) {
  if (!canApply()) return;
  queue = [];
  return applyCode(code, path);
}

export async function applyAll(answer) {
  if (!canApply()) return;
  const blocks = applicable(answer);
  if (!blocks.length) return;
  queue = blocks.slice(1);
  await applyQueued(blocks[0]);
}

async function applyQueued(block) {
  const reviewing = await applyCode(block.code, block.path);
  if (!reviewing) offerNext();
}

function offerNext() {
  if (queue[0]?.source !== state.source) queue = [];
  if (!queue.length) return;
  const target = queue[0].path;
  const saving = hasEdits() && target !== state.openPath;
  nextButton.textContent = (saving ? "Save and next: " : "Next: ") + target + " (" + queue.length + " left)";
  fileNote.append(" ", nextButton);
}

function canApply() {
  if (state.activeRequest || applying || state.saving) {
    fileNote.textContent = "Wait for the current operation to finish, then apply.";
  } else if (editor?.changesLeft()) {
    fileNote.textContent = "Accept or reject the current changes first.";
  } else if (!state.source) {
    fileNote.textContent = "Open a folder first, then apply the code.";
  } else {
    return true;
  }
  return false;
}

export async function applyCode(code, named) {
  if (!canApply()) return false;
  const { source, openPath, openToken } = state;
  const before = editorText();
  const found = named ? resolvePath(named, state.allFiles, state.folderName, source.kind === "helper" ? source.root : "") : { path: openPath };
  if (!found?.path) {
    fileNote.textContent = named ? "Could not identify a unique file for " + named + "." : "Open a file first, then apply the code.";
    return false;
  }
  const path = found.path;
  if (path !== openPath && !discardOk()) return false;
  applying = true;
  try {
    let target = null;
    if (path !== openPath) {
      try {
        target = await source.read(path);
      } catch (error) {
        if (!error.missing || found.exists) throw error;
        target = { path, text: "" };
      }
    }
    const current = target ? target.text : before;
    const merged = mergeEdit(current, code) ?? (await mergeWithModel(path, current, code));
    if (merged === null) return false;
    await loadEditor();
    if (source !== state.source || openToken !== state.openToken || editorText() !== before) {
      fileNote.textContent = "The open file changed while Apply was working. Press Apply again.";
      return false;
    }
    if (merged === current) {
      fileNote.textContent = "That code is already in " + path + ".";
      return false;
    }
    if (target) {
      state.openToken += 1;
      showEditorFile(target);
    }
    if (previewShown()) showPreview(false);
    return Boolean(editor.review(merged));
  } catch (error) {
    fileNote.textContent = "Not applied: " + plainError(error.message);
    return false;
  } finally {
    applying = false;
  }
}

// Like Cursor's apply model: the chosen model gets the file and the block and
// writes the whole file back. Its answer is checked before it is shown.
async function mergeWithModel(path, current, code) {
  const model = modelSelect.value;
  if (!model) {
    fileNote.textContent = "This code has to be fitted into " + path + " by a model. Pick one in the model list, then press Apply again.";
    return null;
  }
  const say = (text) => {
    fileNote.textContent = text;
    status.textContent = text;
  };
  const total = current.split("\n").length;
  state.activeRequest = new AbortController();
  setBusy(true);
  say("Fitting the code into " + path + " with " + modelLabel(model) + "…");
  let reply = "";
  let finished = false;
  try {
    const response = await fetch("/api/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, messages: applyPrompt(path, current, code) }),
      signal: state.activeRequest.signal,
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || "The model could not be reached.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.hikarilm === "answer_was_thinking") reply = "";
        if (event.hikarilm) continue;
        if (event.done) finished = event.done_reason !== "length";
        const piece = event.message?.content || "";
        if (!piece) continue;
        reply += piece;
        say("Fitting the code into " + path + " with " + modelLabel(model) + "… " +
          Math.min(reply.split("\n").length, total) + " of about " + total + " lines written");
      }
    }
  } catch (error) {
    fileNote.textContent = error.name === "AbortError" ? "Stopped. Nothing was applied." : "Not applied: " + plainError(error.message);
    return null;
  } finally {
    state.activeRequest = null;
    setBusy(false);
    refreshState().catch(() => {});
  }
  let merged = fileFromReply(reply);
  if (!finished || merged === null || !merged.trim()) {
    fileNote.textContent = modelLabel(model) + " did not write the whole file back, so nothing was applied.";
    return null;
  }
  const leftOut = merged.split("\n").some((line) => isMarker(line) && !current.includes(line.trim()));
  if (leftOut) {
    fileNote.textContent = modelLabel(model) + " left parts of the file out, so nothing was applied. Try again, or a bigger model.";
    return null;
  }
  merged = merged.replace(/\r\n/g, "\n");
  if (current.endsWith("\n") && !merged.endsWith("\n")) merged += "\n";
  return current.includes("\r\n") ? merged.replace(/\n/g, "\r\n") : merged;
}

// Told by the editor how many changes are left to decide, and how a review ended.
export function reviewChanged({ left, ended }) {
  reviewBox.hidden = !left;
  if (left) {
    reviewText.textContent = left + (left === 1 ? " change" : " changes") +
      " from the reply. Accept or reject each one, or all of them. Nothing is saved until Save.";
    return;
  }
  if (ended === "closed") {
    queue = [];
    return;
  }
  if (ended === "accepted") fileNote.textContent = "Changes accepted in the editor. Press Save to write them to disk.";
  if (ended === "rejected") {
    if (state.proposedFile) closeFile();
    fileNote.textContent = "Changes rejected.";
  }
  refreshFileButtons();
  offerNext();
}

// Listeners and first steps, run by main.js once every part is loaded.
export function start() {
  acceptButton.textContent = "Accept all " + modKeys(isMac ? "⏎" : "Enter");
  rejectButton.textContent = "Reject all " + modKeys(isMac ? "⌫" : "Backspace");
  acceptButton.addEventListener("click", () => editor?.acceptAll());
  rejectButton.addEventListener("click", () => editor?.rejectAll());
}
