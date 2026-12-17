// Workspace tools use the same browser or helper source as the editor.
import { state } from "./state.js";
import { editor, editorText, discardOk, fileNote, loadEditor, showPreview } from "./files.js";
import { showEditorFile } from "./file-actions.js";

function active(project) {
  return project?.source && state.source === project.source;
}

async function read(project, path) {
  if (!active(project)) throw new Error("The workspace has changed.");
  if (!project.listed.includes(path)) throw new Error("Choose a file from workspace_search.");
  const file = await project.source.read(path);
  if (!active(project)) throw new Error("The workspace has changed.");
  return file;
}

function replaceOnce(text, oldText, newText) {
  const at = text.indexOf(oldText);
  if (!oldText || at < 0 || text.indexOf(oldText, at + 1) >= 0 || oldText === newText) {
    throw new Error("The original text must match a single location and the replacement must differ.");
  }
  return text.slice(0, at) + newText + text.slice(at + oldText.length);
}

async function review(project, file, oldText, newText) {
  try {
    if (state.activeRequest || state.saving) throw new Error("Wait for the current operation to finish.");
    if (editor?.changesLeft()) throw new Error("Decide the pending changes before reviewing another edit.");
    const token = state.openToken;
    const before = editorText();
    if (state.openPath !== file.path && !discardOk()) return;
    const latest = await read(project, file.path);
    await loadEditor();
    if (token !== state.openToken || !active(project) || before !== editorText() || state.saving ||
        editor?.changesLeft() || latest.version !== file.version) {
      throw new Error("The file has changed. Ask the model for a fresh edit.");
    }
    const current = state.openPath === file.path ? before : latest.text;
    const next = replaceOnce(current, oldText, newText);
    if (state.openPath !== file.path) {
      state.openToken += 1;
      showEditorFile(latest);
    }
    showPreview(false);
    editor.review(next);
  } catch (error) {
    fileNote.textContent = error.message;
  }
}

async function search(project, query, signal) {
  const term = query.toLowerCase().trim();
  const matches = project.listed.filter((path) => path.toLowerCase().includes(term)).slice(0, term ? 25 : 200);
  if (!term) return matches.join("\n") || "The workspace is empty.";
  let chars = 0;
  for (const path of project.listed) {
    if (matches.length >= 25 || chars >= 2_000_000) break;
    signal.throwIfAborted();
    const file = await read(project, path).catch(() => null);
    if (!active(project)) throw new Error("The workspace has changed.");
    if (!file) continue;
    chars += file.text.length;
    for (const [index, line] of file.text.split("\n").entries()) {
      if (!line.toLowerCase().includes(term)) continue;
      matches.push(path + ":" + (index + 1) + ": " + line.trim().slice(0, 200));
      if (matches.length >= 25) break;
    }
  }
  return matches.join("\n") || "No matches found in the files searched.";
}

export async function workspaceTool(project, { name, arguments: args, ticket }, signal) {
  let output = "", error = "", proposal;
  try {
    if (!active(project)) throw new Error("The workspace has changed.");
    signal.throwIfAborted();
    if (name === "workspace_search") {
      output = await search(project, args.query, signal);
    } else if (name === "workspace_read" || name === "workspace_edit") {
      const file = await read(project, args.path);
      const current = state.openPath === file.path ? editor?.getContext() ?? file.text : file.text;
      if (name === "workspace_read") {
        const first = Number(args.start_line || "1");
        if (!Number.isSafeInteger(first) || first < 1) throw new Error("Choose a positive starting line.");
        const lines = current.split("\n");
        const window = lines.slice(first - 1, first + 119).map((line, index) =>
          (first + index) + ": " + line.slice(0, 500));
        output = file.path + " (" + lines.length + " lines)\n" + window.join("\n").slice(0, 9000);
      } else {
        replaceOnce(current, args.old_text, args.new_text);
        proposal = () => review(project, file, args.old_text, args.new_text);
        output = "Proposed an edit to " + file.path + " for user review. The user can open the diff, then save accepted changes.";
      }
    } else {
      throw new Error("Unknown workspace tool.");
    }
  } catch (failure) {
    error = failure.message;
  }
  const response = await fetch("/api/workspace-tool-result", {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify({ ticket, output: output.slice(0, 10_000), error }),
  });
  if (!response.ok) throw new Error("The helper stopped waiting for the workspace tool.");
  return proposal;
}
