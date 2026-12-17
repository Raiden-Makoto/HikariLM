"""Serve the page and stream one chat reply at a time."""

from __future__ import annotations

import functools
import json
import os
import re
import secrets
import signal
import threading
import traceback
from concurrent.futures import Future
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from helper import (__version__, budget, context, daemon, descriptions, documents, engine, flux, imagegen, lora,
                    joycaption, names, notes, rewrite, rules, search_server, store, thinking, tools, update, voice,
                    welcome, workspace)
from helper.models import (EMBED_NAME, KEEP_ALIVE, KEEPER, ModelError, complete, embed, open_chat, running, show,
                           tags, unload)
from helper.router import ModelRouter, Work
from helper.version import code_stamp

HOST = os.environ.get("HIKARILM_HOST", "127.0.0.1")
PORT = int(os.environ.get("HIKARILM_PORT", "8787"))
WEB_ROOT = Path(__file__).resolve().parent.parent / "web"
MAX_BODY = 48_000_000
MAX_TRANSCRIPT = 20_000_000
CHATS = "/api/chats"
DRAFTS = "/api/drafts"
WORKSPACE = "/api/workspace"
# One page, three addresses: the page shows the section the address names. "/" is the
# welcome page; /index.html opens the section used last.
PAGES = ("/index.html", "/chat", "/chat/", "/editor", "/editor/")
SETUP_PICTURES = "/setup/pictures"
SETUP_LORA = "/setup/lora"
WELCOME = "/welcome"
LORAS = "/api/loras"
RULES = "/api/rules"
VENDOR = ("/vendor/pdf.min.mjs", "/vendor/pdf.worker.min.mjs", "/vendor/codemirror.js", "/vendor/marked.esm.js",
          "/vendor/katex.min.js")
# The page's own scripts and styles: web/js/*.js and web/css/*.css, plain names only.
PAGE_PART = re.compile(r"/(js|css)/([a-z0-9-]+\.(?:js|css))")
IMAGES = "/api/images"

router = ModelRouter(unload)
work = Work()
workspace_calls = {}
workspace_calls_lock = threading.Lock()
indexer = notes.Indexer(embed)
STARTED_WITH = code_stamp()


def _guarded(method):
    """A bug in a request must reach the page as a message. Left alone, the connection
    just closes and the browser says only "Failed to fetch"."""
    @functools.wraps(method)
    def run(self) -> None:
        try:
            method(self)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            traceback.print_exc()
            message = (f"The helper hit a bug: {type(error).__name__}: {error}. The details are in the "
                       "window where HikariLM runs.")
            if getattr(self, "_streaming", False):
                self._stream_line({"error": message})
            elif not getattr(self, "_answered", False):
                self._send_json({"error": message}, status=500)
            self.close_connection = True
    return run


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if not self._same_origin() or self._workspace("GET"):
            return
        if self.path == "/api/state":
            self._send_json({**self._loaded(), "code": STARTED_WITH, "version": __version__, "pid": os.getpid(),
                             "background": bool(os.environ.get("HIKARILM_BACKGROUND"))})
            return
        if self.path == "/api/update":
            try:
                self._send_json(update.status())
            except update.UpdateError as error:
                self._send_json({"git": True, "error": str(error)})
            return
        if self.path == "/api/welcome":
            models = welcome.listing()
            self._send_json({"models": models, "groups": list(welcome.GROUPS), "version": __version__,
                             "chat": len(tags())})
            return
        if self.path == "/api/pictures":
            pictures, notes_ = imagegen.picture_models()
            self._send_json({"models": [item["label"] for item in pictures], "ids": [item["id"] for item in pictures],
                             "notes": notes_,
                             "ready": engine.pictures_ready(), "get": imagegen.GET_ONE,
                             "choices": imagegen.CHOICES})
            return
        if self.path.startswith(IMAGES + "/") and self.path.endswith(".png"):
            try:
                self._send_bytes(imagegen.read(self.path[len(IMAGES) + 1:-4]), "image/png")
            except (FileNotFoundError, ValueError):
                self._send_json({"error": "picture not found"}, status=404)
            return
        if self.path == "/api/settings":
            self._send_json(context.load_settings())
            return
        if self.path == "/api/voice":
            self._send_json(voice.status())
            return
        if self.path == RULES:
            self._send_json({**rules.load(), "folder_files": list(rules.FOLDER_FILES)})
            return
        if self.path == LORAS:
            self._send_json({"loras": lora.listing(), "for": lora.VARIANT})
            return
        if urlparse(self.path).path in (LORAS + "/browse", LORAS + "/search"):
            # LoRA files from this Mac: folders and .safetensors files only, by name and size.
            query = parse_qs(urlparse(self.path).query)
            try:
                if self.path.startswith(LORAS + "/browse"):
                    self._send_json(lora.browse(query.get("path", [""])[0]))
                else:
                    self._send_json(lora.search(query.get("q", [""])[0]))
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            return
        if self.path.startswith("/api/context?"):
            model = parse_qs(urlparse(self.path).query).get("model", [""])[0]
            out = {"model": model}
            try:
                settings = context.load_settings()
                room = self._room(model, settings)
                out.update(room)
                out["threshold"] = context.threshold_for(settings, room["num_ctx"])
            except ModelError as error:
                out["error"] = str(error)
            self._send_json(out)
            return
        if self.path == "/api/notes":
            self._send_json({**notes.count(), "error": indexer.last_error})
            return
        if self.path == "/api/tags":
            # Picture models are listed apart: they answer with a picture, never with words.
            chat = tags()
            pictures, notes_ = imagegen.picture_models()
            captioners, caption_notes = engine.captioners()
            self._send_json({"models": chat, "vision": imagegen.vision_models(chat, show), "pictures": pictures,
                             "captioners": captioners, "captioner_notes": caption_notes,
                             "picture_notes": notes_, "sizes": imagegen.SIZES,
                             "thinkers": [name for name in chat if thinking.always_thinks(name)]})
            return
        if self.path == CHATS:
            self._send_json({"chats": store.listing()})
            return
        if self.path.startswith(DRAFTS + "/"):
            try:
                self._send_json(store.load_draft(self._chat_id()))
            except FileNotFoundError:
                self._send_json({"error": "no draft"}, status=404)
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            return
        if self.path.startswith(CHATS + "/"):
            try:
                self._send_json(store.load(self._chat_id()))
            except FileNotFoundError:
                self._send_json({"error": "chat not found"}, status=404)
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            return
        if urlparse(self.path).path in PAGES:
            self._send_file(WEB_ROOT / "index.html", "text/html; charset=utf-8")
            return
        if urlparse(self.path).path.rstrip("/") == SETUP_PICTURES:
            self._send_file(WEB_ROOT / "setup-pictures.html", "text/html; charset=utf-8")
            return
        if urlparse(self.path).path.rstrip("/") in (WELCOME, ""):
            self._send_file(WEB_ROOT / "welcome.html", "text/html; charset=utf-8")
            return
        if urlparse(self.path).path.rstrip("/") == SETUP_LORA:
            self._send_file(WEB_ROOT / "setup-lora.html", "text/html; charset=utf-8")
            return
        if urlparse(self.path).path.rstrip("/") == "/generate":
            # Pictures used to have their own section here; they are made in Chat now.
            self.send_response(301)
            self.send_header("Location", "/chat")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        path = urlparse(self.path).path
        if path in ("/icon.svg", "/favicon.ico"):
            self._send_file(WEB_ROOT / "icon.svg", "image/svg+xml")
            return
        if path in VENDOR:
            self._send_file(WEB_ROOT / "vendor" / path.rsplit("/", 1)[1], "text/javascript; charset=utf-8")
            return
        part = PAGE_PART.fullmatch(path)
        if part and (WEB_ROOT / part[1] / part[2]).is_file():
            kind = "text/javascript" if part[1] == "js" else "text/css"
            self._send_file(WEB_ROOT / part[1] / part[2], kind + "; charset=utf-8")
            return
        self._send_json({"error": "not found"}, status=404)

    def do_PUT(self) -> None:
        if not self._same_origin() or self._workspace("PUT"):
            return
        if self.path == "/api/settings":
            try:
                self._send_json(context.save_settings(self._body(MAX_BODY)))
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            except OSError as error:
                self._send_json({"error": f"could not save: {error.strerror or error}"}, status=500)
            return
        if self.path == RULES:
            try:
                self._send_json(rules.save(self._body(MAX_BODY)))
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            except OSError as error:
                self._send_json({"error": f"could not save: {error.strerror or error}"}, status=500)
            return
        if self.path.startswith(DRAFTS + "/"):
            try:
                payload = self._body(MAX_BODY)
                kept = store.save_draft(self._chat_id(), payload.get("text"), payload.get("files"))
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
                return
            except OSError as error:
                self._send_json({"error": f"could not save: {error.strerror or error}"}, status=500)
                return
            self._send_json({"kept": kept})
            return
        if not self.path.startswith(CHATS + "/"):
            self._send_json({"error": "not found"}, status=404)
            return
        try:
            payload = self._body(MAX_TRANSCRIPT)
            summary = store.save(self._chat_id(), payload.get("model"), payload.get("messages"))
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        except OSError as error:
            self._send_json({"error": f"could not save: {error.strerror or error}"}, status=500)
            return
        indexer.chat(summary["id"])
        self._send_json(summary)

    def do_PATCH(self) -> None:
        if not self._same_origin():
            return
        if self.path == "/api/folders":
            try:
                payload = self._body(MAX_BODY)
                self._send_json(store.rename_folder(payload.get("from"), payload.get("to")))
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
            except OSError as error:
                self._send_json({"error": f"could not change folder: {error.strerror or error}"}, status=500)
            return
        if not self.path.startswith(CHATS + "/"):
            self._send_json({"error": "not found"}, status=404)
            return
        try:
            payload = self._body(MAX_BODY)
            self._send_json(store.patch(self._chat_id(), payload))
            indexer.chat(self._chat_id())
        except FileNotFoundError:
            self._send_json({"error": "chat not found"}, status=404)
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
        except OSError as error:
            self._send_json({"error": f"could not rename: {error.strerror or error}"}, status=500)

    def do_DELETE(self) -> None:
        if not self._same_origin() or self._workspace("DELETE"):
            return
        if self.path.startswith(DRAFTS + "/"):
            store.delete_draft(self._chat_id())
            self._send_json({"deleted": True})
            return
        if self.path.startswith(IMAGES + "/"):
            try:
                removed = imagegen.delete(self.path[len(IMAGES) + 1:])
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
                return
            except OSError as error:
                self._send_json({"error": f"could not delete: {error.strerror or error}"}, status=500)
                return
            self._send_json({"deleted": removed}, status=200 if removed else 404)
            return
        if not self.path.startswith(CHATS + "/"):
            self._send_json({"error": "not found"}, status=404)
            return
        made = store.picture_ids(self._chat_id())
        attached = store.attached_keys(self._chat_id())
        try:
            removed = store.delete(self._chat_id())
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        except OSError as error:
            self._send_json({"error": f"could not delete: {error.strerror or error}"}, status=500)
            return
        indexer.forget_chat(self._chat_id())
        if removed:
            # The pictures a chat made belong to it, so they go with it.
            for image_id in made:
                try:
                    imagegen.delete(image_id)
                except (OSError, ValueError):
                    pass
            # So does what was read from the pictures attached to it, and the notes made of
            # that, unless another chat has the same picture.
            for key in attached - store.attached_keys_everywhere():
                descriptions.delete(key)
                descriptions.delete(key + "-look")
                indexer.forget_picture(key)
        self._send_json({"deleted": removed}, status=200 if removed else 404)

    def do_POST(self) -> None:
        if not self._same_origin() or self._workspace("POST"):
            return
        if self.path == "/api/workspace-tool-result":
            self._workspace_tool_result()
            return
        if self.path == "/api/generate":
            self._generate()
            return
        if self.path == "/api/search":
            self._search()
            return
        if self.path == "/api/update":
            self._update()
            return
        if self.path == "/api/speak":
            # Beside the chat model, so it never waits on a chat or makes one wait.
            self._speak()
            return
        if urlparse(self.path).path == "/api/transcribe":
            self._transcribe()
            return
        if self.path in (LORAS, LORAS + "/trigger", LORAS + "/tags", LORAS + "/remove", LORAS + "/local"):
            self._loras()
            return
        if self.path not in ("/api/chat", "/api/describe", "/api/rewrite", "/api/apply"):
            self._send_json({"error": "not found"}, status=404)
            return
        busy = work.start_chat()
        if busy:
            self._send_json({"error": busy, "busy": True}, status=409)
            return
        try:
            # The keepalive check leaves a model alone while a request here is using it.
            with ExitStack() as self._models:
                if self.path == "/api/describe":
                    self._describe()
                elif self.path == "/api/rewrite":
                    self._rewrite()
                elif self.path == "/api/apply":
                    self._apply()
                else:
                    self._chat()
        finally:
            work.end_chat()

    def _workspace_tool_result(self) -> None:
        try:
            payload = self._body(150_000)
            ticket, output, error = payload.get("ticket"), payload.get("output"), payload.get("error", "")
            if not all(isinstance(value, str) for value in (ticket, output, error)):
                raise ValueError("Invalid workspace tool result.")
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        with workspace_calls_lock:
            waiting = workspace_calls.pop(ticket, None)
            if waiting is not None:
                waiting.set_result({"output": output[:10_000], **({"error": error[:500]} if error else {})})
        self._send_json({"received": waiting is not None}, status=200 if waiting is not None else 404)

    def _workspace_tool(self, call: dict) -> dict:
        ticket = secrets.token_urlsafe(24)
        waiting = Future()
        with workspace_calls_lock:
            workspace_calls[ticket] = waiting
        try:
            if self._stream_line({"hikarilm": "workspace_tool", "ticket": ticket, **call}):
                try:
                    return waiting.result(timeout=20)
                except TimeoutError:
                    pass
            return {"output": "", "error": "The editor did not respond to the workspace tool."}
        finally:
            with workspace_calls_lock:
                workspace_calls.pop(ticket, None)

    def _refuse_picture_model(self, model: str) -> bool:
        """Picture models make pictures and never answer messages. True if refused."""
        if not imagegen.is_picture_model(model):
            return False
        self._send_json({"error": f"{names.label(model)} makes pictures and cannot answer messages. "
                                  "Pick a chat model to talk, or send it a description of a picture."},
                        status=400)
        return True

    def _chat(self) -> None:
        try:
            model, messages, keep_alive = self._read_chat()
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        if self._refuse_picture_model(model):
            return
        if joycaption.is_captioner(model):
            self._send_json({"error": f"{names.label(model)} writes captions for pictures and does not chat. Pick it "
                                      "under Settings, Read pictures with, and chat with a chat model."}, status=400)
            return
        messages, ruled_by, added = rules.apply(messages, self._rules)
        self._models.enter_context(KEEPER.using(model, keep_alive))
        settings = context.load_settings()
        try:
            room = self._room(model, settings)
        except ModelError as error:
            self._send_json({"error": str(error)}, status=502)
            return
        num_ctx = room["num_ctx"]
        think = thinking.think_value(model, show(model), settings["thinking"])
        docs = documents.gather(messages)
        messages = self._without_files(messages, bool(docs))
        decision = context.compaction_needed(messages, settings, num_ctx)
        system = [m for m in messages[:1] if m["role"] == "system"]
        first = decision["start"]
        active = system + messages[first:]
        summary = decision["summary"]
        self._stream_start()
        started = True
        definitions = tools.available(settings, model, engine.bitnet_model(model), self._editor, self._editor_workspace)
        allowed_tools = {tool["function"]["name"] for tool in definitions}
        offered = tools.text_tokens(definitions) if definitions else 0
        self._stream_line({"hikarilm": "context", **room, "tokens": decision["tokens"] + offered,
                           "threshold": decision["threshold"]})
        if ruled_by:
            self._stream_line({"hikarilm": "rules", "from": ruled_by, "num_ctx": num_ctx,
                               "tokens": context.estimate_tokens(messages[0]["content"])})
        if decision["cut"] is not None:
            # Like Open WebUI: summarize the older part with the same model, keep the rest.
            self._stream_line({"hikarilm": "compaction", "done": False})
            cut = decision["cut"]
            compacted = messages[decision["start"]:cut]
            recent = messages[cut:]
            max_tokens = settings["compaction"]["max_tokens"]
            prompt = context.summary_prompt(settings["compaction"]["prompt"], compacted, recent, summary,
                                            num_ctx - max_tokens - 256)
            try:
                router.begin(model)
                # Thinking would spend the summary's tokens before any summary is written.
                written = complete(model, [{"role": "user", "content": prompt}],
                                   {"num_ctx": num_ctx, "num_predict": max_tokens}, keep_alive,
                                   think=None if think is None else thinking.off(model))
                router.commit(model)
                summary = written.strip() or context.fallback_summary(summary, compacted)
                active = system + recent
                first = cut
                # The page counts its own messages, without a system message added for the rules.
                self._stream_line({"hikarilm": "compaction", "done": True, "checkpoint": cut - added,
                                   "summary": summary, "dropped": len(compacted), "kept": len(recent)})
            except ModelError as error:
                # Like Open WebUI: a failed compaction sends the whole active window instead.
                self._stream_line({"hikarilm": "compaction", "done": True, "error": str(error)})
        if getattr(self, "_gone", False):
            return
        sent = context.with_summary(active, summary)
        if docs:
            # Where message i of the chat sits in `sent`, if it is still in the active window.
            shift = len(sent) - len(active) + len(system) - first
            fitted = self._fit_documents(model, docs, sent, lambda i: i + shift if i >= first else None,
                                         num_ctx, think, keep_alive, settings)
            if fitted is None:
                return
            sent = fitted
        options = {"num_ctx": num_ctx}
        budget_tokens = settings["thinking"]["budget"]
        if think is not None and think is not False:
            # Thinking takes context too: never more than is left after the prompt and the reply.
            left = num_ctx - context.estimate_messages(sent) - documents.reply_room(num_ctx)
            budget_tokens = max(256, min(budget_tokens or left, left))
        offer = {"tools": definitions, "tools_text": tools.prompt(definitions)} if definitions else None
        asked, answers, seen = sent, [], set()
        while True:
            try:
                router.begin(model)
                response = open_chat(model, sent, keep_alive, options, think, offer)
            except ModelError as error:
                if started:
                    self._stream_line({"error": str(error)})
                return
            router.commit(model)
            watch = tools.CallWatch() if definitions else None
            thought = self._stream_reply(response, budget_tokens, watch)
            if getattr(self, "_gone", False) or not (watch and watch.call):
                break
            if offer is None:
                # Given its results with no tool, it called again anyway: the answer ends here.
                self._stream_line({"message": {"role": "assistant", "content": ""}, "done": True})
                return
            key = tools.same_call(watch.call)
            failed = sum("error" in answer for answer in answers)
            if key in seen or len(answers) >= tools.MAX_CALLS or failed >= tools.MAX_ERRORS:
                # Small models can run the same code over and over, or keep getting it wrong.
                # They get what it printed as text with the question, and no tool, so they
                # answer from it.
                sent, offer = tools.answer_from(asked, answers), None
                continue
            seen.add(key)
            # Show the call while it runs, then give the model the result.
            call = watch.call
            name = call["name"]
            code = call.get("code") or ""
            if not self._stream_line({"hikarilm": "tool_start", "name": name, "code": code}):
                return
            if name not in allowed_tools or call.get("error"):
                answer = {"output": "", "error": call.get("error") or "This tool is unavailable in this chat."}
            elif name in tools.WORKSPACE_NAMES:
                answer = self._workspace_tool(call)
            else:
                answer = tools.run(call)
            answer.update(name=name, code=code)
            answers.append(answer)
            # Not "error": that ends the reply on the page.
            shown = {("tool_error" if field == "error" else field): value for field, value in answer.items()}
            if not self._stream_line({"hikarilm": "tool", **shown}):
                return
            sent = sent + tools.as_messages(watch.written(), watch.call, answer, len(answers))
        if thought is None or getattr(self, "_gone", False):
            return
        # Thinking reached the limit before any answer: ask again with thinking off and
        # the reasoning so far, so the model answers now.
        self._stream_line({"hikarilm": "thinking_cut", "budget": budget_tokens})
        # The reasoning goes back in as prompt, so keep only what leaves room for the answer.
        keep = max(1000, (num_ctx - context.estimate_messages(sent) - documents.reply_room(num_ctx)) * 4)
        if len(thought) > keep:
            thought = thought[:keep // 2] + "\n[…]\n" + thought[-(keep // 2):]
        try:
            response = open_chat(model, thinking.answer_now(sent, thought), keep_alive, options,
                                 None if think is None else thinking.off(model))
        except ModelError as error:
            self._stream_line({"error": str(error)})
            return
        if self._stream_reply(response, budget_tokens) is not None:
            # It kept thinking even when told not to; end the reply here.
            self._stream_line({"hikarilm": "thinking_cut", "budget": budget_tokens, "final": True})
            self._stream_line({"message": {"role": "assistant", "content": ""}, "done": True})

    def _stream_reply(self, response, budget_tokens: int | None, watch: tools.CallWatch | None = None) -> str | None:
        """Pass a chat stream to the page, with inline <think> text moved to `thinking`.
        Returns the reasoning if thinking reached budget_tokens before any answer (the
        stream is stopped there), otherwise None. Each streamed piece is about one token.
        With a watch, a tool call is kept from the page and the stream stops once it is
        written; watch.call has it then."""
        split = thinking.InlineThink()
        thought, pieces, answered = "", 0, False
        try:
            while True:
                line = response.readline()
                if not line:
                    return None
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                message = event.get("message")
                if isinstance(message, dict):
                    written = str(message.get("content") or "")
                    if watch:
                        written = watch.feed(written) + (watch.flush() if event.get("done") else "")
                    inline, content = split.feed(written)
                    if watch and watch.call:
                        event["done"] = False
                    if event.get("done") or (watch and watch.call):
                        more_thought, more_content = split.flush()
                        inline, content = inline + more_thought, content + more_content
                    taken_back = split.take_back()
                    if taken_back:
                        thought += taken_back
                        answered = False
                        if not self._stream_line({"hikarilm": "answer_was_thinking"}):
                            return None
                    reasoning = str(message.get("thinking") or "") + inline
                    event["message"] = {**message, "content": content, "thinking": reasoning}
                    if reasoning:
                        pieces += 1
                        thought += reasoning
                    if content.strip():
                        answered = True
                if not self._stream_line(event):
                    return None
                if watch and watch.call:
                    return None
                if budget_tokens and not answered and pieces >= budget_tokens and not event.get("done"):
                    return thought
        finally:
            response.close()

    @staticmethod
    def _without_files(messages: list[dict], has_docs: bool) -> list[dict]:
        """The chat with its file text taken out, so compaction weighs only the conversation.
        A message keeps a line naming its files. Reported usage counted the file text, so
        it is dropped and the conversation is estimated instead."""
        out = []
        for message in messages:
            entry = {key: value for key, value in message.items() if key != "files"}
            names = [file["name"] for file in message.get("files") or []]
            if names:
                entry["content"] = documents.mention(names) + "\n\n" + message["content"]
            if has_docs:
                entry.pop("usage", None)
            out.append(entry)
        return out

    def _fit_documents(self, model: str, docs: list[dict], sent: list[dict], at, num_ctx: int, think,
                       keep_alive: str, settings: dict) -> list[dict] | None:
        """Put the chat's documents into `sent`: whole if they fit, else notes from reading all
        of them (for a request about the whole thing) or the passages closest to the question.
        None if the page went away while reading."""
        think_on = think is not None and think is not False
        room = (num_ctx - context.estimate_messages(sent) - documents.reply_room(num_ctx)
                - (documents.thinking_room(num_ctx, settings["thinking"]["budget"]) if think_on else 0) - 64)
        room = max(room, 300)
        sent = list(sent)
        last = len(sent) - 1
        if sum(documents.tokens(documents.block(doc["name"], doc["text"])) for doc in docs) <= room:
            # Each file stays in the message it came with, so the kept prompt cache still matches.
            placed: dict[int, list[str]] = {}
            for doc in docs:
                target = at(doc["message"])
                placed.setdefault(last if target is None else target, []).append(documents.block(doc["name"], doc["text"]))
            for target, blocks in placed.items():
                sent[target] = {**sent[target], "content": "\n\n".join(blocks) + "\n\n" + sent[target]["content"]}
            return sent
        text, info = None, None
        if documents.wants_whole(self._question):
            off = None if think is None else thinking.off(model)

            def ask(prompt: str, limit: int) -> str:
                router.begin(model)
                written = complete(model, [{"role": "user", "content": prompt}],
                                   {"num_ctx": num_ctx, "num_predict": limit}, keep_alive, think=off)
                router.commit(model)
                return written

            def progress(name: str, part: int, parts: int) -> bool:
                return self._stream_line({"hikarilm": "reading", "name": name, "part": part, "parts": parts})

            try:
                got = documents.notes(docs, model, num_ctx, room, ask, progress)
            except ModelError as error:
                self._stream_line({"hikarilm": "reading", "error": str(error)})
                got = ()
            if got is None or getattr(self, "_gone", False):
                return None
            if got:
                text, info = got
        if text is None:
            text, info = documents.excerpts(self._question, docs, room, embed)
        self._stream_line({"hikarilm": "documents", **info})
        sent[last] = {**sent[last], "content": text + "\n\n" + sent[last]["content"]}
        return sent

    def _room(self, model: str, settings: dict) -> dict:
        """How much context this model gets."""
        return budget.plan(context.requested_context(settings, model), show(model))

    def _describe(self) -> None:
        """Have a vision model write a picture down as text, once.

        Streams what the model writes so the page can show progress and stop, then
        one last line, {"description": ...}. A picture already described is
        answered from descriptions/ without loading a model at all.
        """
        try:
            payload = self._body(MAX_BODY)
            model = payload.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model is required")
            model = model.strip()
            name = payload.get("name") if isinstance(payload.get("name"), str) else "picture"
            image = payload.get("image")
            if payload.get("purpose", "code") not in descriptions.PURPOSES:
                raise ValueError("purpose is not one of the choices")
            suffix, prompt = descriptions.PURPOSES[payload.get("purpose", "code")]
            key = descriptions.image_key(image) + suffix
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        if self._refuse_picture_model(model):
            return
        self._models.enter_context(KEEPER.using(model))
        saved = descriptions.load(key)
        if saved:
            self._stream_start()
            self._stream_line({"description": saved["text"], "cached": True, "model": saved.get("model", "")})
            return
        previous = router.large
        try:
            room = self._room(model, context.load_settings())
            router.begin(model)
            if joycaption.is_captioner(model):
                # JoyCaption is prompted its makers' way, with their sampling.
                response = open_chat(model, joycaption.messages(payload.get("purpose", "code"), image), KEEP_ALIVE,
                                     {"num_ctx": room["num_ctx"], "num_predict": joycaption.MAX_TOKENS,
                                      **joycaption.SAMPLING})
            else:
                response = open_chat(
                    model, [{"role": "user", "content": prompt, "images": [image]}], KEEP_ALIVE,
                    {"num_ctx": room["num_ctx"]})
        except ModelError as error:
            self._send_json({"error": str(error)}, status=502)
            return
        router.commit(model)
        self._stream_start()
        self._stream_line(self._loaded_line(model, previous))
        text = ""
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("error"):
                    self._stream_line({"error": str(event["error"])})
                    return
                text += (event.get("message") or {}).get("content", "")
                # Only progress goes to the page; the answer is sent once, at the end.
                self._stream_line({"progress": len(text), "text": (event.get("message") or {}).get("content", "")})
                if event.get("done"):
                    break
            text = text.strip()
            if not text:
                self._stream_line({"error": "The model sent no description of the picture."})
                return
            descriptions.save(key, text, model, name)
            # A reference's look is for drawing; only what was read for a chat becomes a note.
            if not suffix:
                indexer.picture(key)
            self._stream_line({"description": text[:descriptions.MAX_TEXT], "cached": False, "model": model})
        except (BrokenPipeError, ConnectionResetError):
            return
        except OSError as error:
            self._stream_line({"error": f"The description could not be saved: {error.strerror or error}"})
        finally:
            response.close()

    def _update(self) -> None:
        """git pull, and when it brought anything, restart with the new code."""
        busy = "A reply is still being written." if work.chats else "A picture is being made." if work.picture else ""
        if busy:
            self._send_json({"error": busy + " Wait for it to finish, then update."}, status=409)
            return
        try:
            pulled = update.pull()
        except update.UpdateError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        self._send_json({**pulled, "restarting": pulled["updated"]})
        if pulled["updated"]:
            print(f"Updated {pulled['from']} to {pulled['to']}. Restarting.", flush=True)
            daemon.restart_later(HOST, PORT)

    @staticmethod
    def _loaded_line(model: str, previous: str | None) -> dict:
        """Which model is in memory now, and which one left to make room for it."""
        return {"hikarilm": "loaded", "model": model, "unloaded": previous if previous not in (None, model) else None}

    def _rewrite(self) -> None:
        """Have a chat model turn a request for a picture into a description FLUX.2 can draw,
        or, with "tags", the user's model that writes booru tags turn it into tags for a LoRA
        trained on them.

        Streams {"text"} pieces as they are written, then {"prompt": ...}. `reference` is
        what a vision model wrote about an attached picture, if there was one.
        """
        try:
            payload = self._body(MAX_BODY)
            model, request, reference = payload.get("model"), payload.get("request"), payload.get("reference", "")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model is required")
            if not isinstance(request, str) or not request.strip():
                raise ValueError("Write what the picture should show.")
            if len(request) > imagegen.MAX_PROMPT:
                raise ValueError(f"The request is longer than {imagegen.MAX_PROMPT} characters.")
            if not isinstance(reference, str):
                raise ValueError("reference must be text")
            model = model.strip()
            tags = payload.get("tags") is True
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        if self._refuse_picture_model(model):
            return
        setting = "Make tags with" if tags else "Rewrite prompts with"
        if thinking.always_thinks(model):
            self._send_json({"error": f"{names.label(model)} thinks before every answer, which is slow and wordy for "
                                      f"a picture prompt. Choose another model under Settings, {setting}."},
                            status=400)
            return
        self._models.enter_context(KEEPER.using(model))
        previous = router.large
        try:
            room = self._room(model, context.load_settings())
            think = thinking.think_value(model, show(model), {"enabled": False})
            router.begin(model)
            asked = (rewrite.tag_messages(request, reference[:descriptions.MAX_TEXT]) if tags else
                     rewrite.messages(request, reference[:descriptions.MAX_TEXT], payload.get("shown") is True))
            response = open_chat(model, asked, KEEP_ALIVE,
                                 {"num_ctx": room["num_ctx"], "num_predict": rewrite.MAX_TOKENS}, think)
        except ModelError as error:
            self._send_json({"error": str(error)}, status=502)
            return
        router.commit(model)
        self._stream_start()
        self._stream_line(self._loaded_line(model, previous))
        text = ""
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("error"):
                    self._stream_line({"error": str(event["error"])})
                    return
                piece = (event.get("message") or {}).get("content", "")
                text += piece
                if piece and not self._stream_line({"text": piece}):
                    return
                if event.get("done"):
                    break
            prompt = (rewrite.clean_tags(text) if tags else rewrite.clean(text))[:imagegen.MAX_PROMPT]
            if not prompt:
                self._stream_line({"error": f"{names.label(model)} wrote no " + ("tags" if tags else "prompt") +
                                   ". Press Rewrite again, or draw your words as they are."})
                return
            self._stream_line({"prompt": prompt, "model": model})
        except (BrokenPipeError, ConnectionResetError):
            return
        finally:
            response.close()

    def _apply(self) -> None:
        """Have a model write a file back with an edit in it, for Apply when the edit's own lines do
        not show where it goes. Only the file and the edit go: no rules, notes, tools, thinking or
        compaction, which would change the file or cut it short. The context is made big enough
        for the file and the edit twice (read, then written back), up to what the model was
        trained for. Streams the model's lines as /api/chat does."""
        try:
            payload = self._body(MAX_BODY)
            model, messages = payload.get("model"), payload.get("messages")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model is required")
            if not isinstance(messages, list) or not messages or not all(
                    isinstance(m, dict) and isinstance(m.get("content"), str) and m.get("role") in ("system", "user")
                    for m in messages):
                raise ValueError("messages must be the file and the edit")
            model = model.strip()
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        if self._refuse_picture_model(model):
            return
        self._models.enter_context(KEEPER.using(model))
        previous = router.large
        try:
            room = self._room(model, context.load_settings())
            need = 2 * context.estimate_messages(messages) + 512
            num_ctx = max(room["num_ctx"], need)
            if room.get("trained"):
                num_ctx = min(num_ctx, room["trained"])
            if need > num_ctx:
                self._send_json({"error": f"The file is too long for {names.label(model)} to write back whole "
                                          f"(about {need:,} tokens, and it reads {num_ctx:,}). Apply a smaller part, "
                                          "or use a model with a longer context."}, status=400)
                return
            think = thinking.think_value(model, show(model), {"enabled": False})
            router.begin(model)
            response = open_chat(model, messages, KEEP_ALIVE, {"num_ctx": num_ctx}, think)
        except ModelError as error:
            self._send_json({"error": str(error)}, status=502)
            return
        router.commit(model)
        self._stream_start()
        self._stream_line(self._loaded_line(model, previous))
        try:
            while True:
                line = response.readline()
                if not line:
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not self._stream_line(event) or event.get("done") or event.get("error"):
                    break
        except (BrokenPipeError, ConnectionResetError):
            return
        finally:
            response.close()

    def _generate(self) -> None:
        """Make one picture. Streams {"hikarilm":"loading"}, then {"progress", "total"} lines,
        then {"image": notes} once it is saved. Stop (the page going away) saves nothing.

        The model is a FLUX.2 model flux.py found; it runs in the same worker slot as the
        chat models, so the chat model leaves memory first.
        """
        try:
            request = imagegen.clean_request(self._body(MAX_BODY))
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        model = request["model"]
        picture = flux.find(model)
        if picture is None:
            if model in engine.names():
                message = f"{names.label(model)} answers messages and cannot make pictures. Choose a picture model."
            else:
                message = f"{names.label(model)} is not downloaded. Get FLUX.2 klein with:  {imagegen.GET_ONE}"
            self._send_json({"error": message}, status=400)
            return
        try:
            imagegen.attach_lora(request, picture)
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        busy = work.start_picture()
        if busy:
            self._send_json({"error": busy, "busy": True}, status=409)
            return
        try:
            self._stream_start()
            self._stream_line({"hikarilm": "loading", "model": model, "unloading": router.large
                               if router.large and router.large != model else None,
                               "lora": (request.get("lora") or {}).get("label")})
            with KEEPER.using(model):
                self._draw(request, picture)
        finally:
            work.end_picture()

    def _draw(self, request: dict, picture: dict) -> None:
        model = request["model"]

        def progress(step: int, total: int) -> None:
            router.commit(model)
            self._stream_line({"progress": step, "total": total})

        try:
            router.begin(model)
            image = engine.make_picture(picture, request, progress, lambda: getattr(self, "_gone", False))
            if image is None or not self._stream_line({"progress": -1, "total": 0}):
                return
            self._stream_line({"image": imagegen.save(image, request)})
        except (ModelError, ValueError) as error:
            self._stream_line({"error": str(error)})
        except OSError as error:
            self._stream_line({"error": f"The picture could not be saved: {error.strerror or error}"})

    def _loras(self) -> None:
        """Look up a LoRA by its Hugging Face repo (and add it, with "add"), change its trigger
        word, or take it off the list. A LoRA that cannot be drawn is answered with why, and
        never added."""
        try:
            body = self._body(10_000)
            if self.path.endswith("/trigger"):
                self._send_json({"lora": lora.set_trigger(str(body.get("id") or ""), body.get("trigger"))})
            elif self.path.endswith("/tags"):
                self._send_json({"lora": lora.set_tags(str(body.get("id") or ""), body.get("tags"))})
            elif self.path.endswith("/local"):
                if body.get("add") is True:
                    added = lora.add_local(str(body.get("path") or ""))
                    self._send_json({"lora": added, "loras": lora.listing()})
                else:
                    self._send_json({"found": lora.inspect(Path(str(body.get("path") or "")))})
            elif self.path.endswith("/remove"):
                self._send_json({"removed": lora.remove(str(body.get("id") or ""))})
            else:
                found = lora.look_up(str(body.get("repo") or ""))
                if body.get("add") is True and not found.get("error"):
                    lora.add(found)
                self._send_json({"found": found, "loras": lora.listing()})
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)

    def _speak(self) -> None:
        """Reads lines aloud: {"audio", "rate", "line"} lines as Kokoro makes them, then {"done"}."""
        try:
            lines, voice_name, speed = voice.check_request(self._body(MAX_BODY))
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        reading = voice.speak(lines, voice_name, speed)
        try:
            try:
                event = next(reading, None)
            except ModelError as error:
                self._send_json({"error": str(error)}, status=503)
                return
            self._stream_start()
            try:
                while event is not None:
                    if not self._stream_line(event):
                        return
                    event = next(reading, None)
                self._stream_line({"done": True})
            except ModelError as error:
                self._stream_line({"error": str(error)})
        finally:
            reading.close()

    def _transcribe(self) -> None:
        """Writes down a recording: 16 kHz mono 16-bit PCM as the body, ?model= and ?language=
        (none to detect it). Streams {"text"} for each part as it is written, then {"done"}."""
        query = parse_qs(urlparse(self.path).query)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > voice.MAX_AUDIO:
            # Read what was sent, so the page gets this answer rather than a reset connection.
            left = length if 0 < length <= 4 * voice.MAX_AUDIO else 0
            while left > 0:
                left -= len(self.rfile.read(min(left, 1 << 20)) or b"x" * left)
            self._send_json({"error": f"the recording is missing or longer than {voice.MAX_SECONDS // 60} minutes"},
                            status=400)
            return
        audio = self.rfile.read(length)
        language = query.get("language", [""])[0].strip().lower()
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            self._send_json({"error": "language must be a code such as en"}, status=400)
            return
        try:
            writing = voice.transcribe(audio, query.get("model", [""])[0], language or None)
            event = next(writing, None)
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        except ModelError as error:
            self._send_json({"error": str(error)}, status=503)
            return
        try:
            self._stream_start()
            try:
                while event is not None:
                    if not self._stream_line(event):
                        return
                    event = next(writing, None)
            except ModelError as error:
                self._stream_line({"error": str(error)})
        finally:
            writing.close()

    def _loaded(self) -> dict:
        """What is really in memory, asked of the MLX worker rather than remembered, since
        models leave on their own when the keepalive runs out."""
        loaded = [item for item in running() if item["name"] and item["name"] != EMBED_NAME]
        if not loaded:
            return {"large_model": None, "unloads_at": None}
        pick = loaded[0]
        return {"large_model": pick["name"], "unloads_at": KEEPER.leaves_at(pick["name"])}

    def _search(self) -> None:
        """A few earlier notes close to a question. Never an error: a send must not wait on this."""
        try:
            payload = self._body(MAX_BODY)
            query = payload.get("query")
            exclude = payload.get("exclude")
            if not isinstance(query, str):
                raise ValueError("query is required")
            source = notes.chat_source(exclude) if isinstance(exclude, str) and exclude else ""
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        try:
            found = notes.search(query, embed, exclude=source)
        except (ModelError, ValueError, OSError) as error:
            self._send_json({"notes": [], "error": str(error)})
            return
        self._send_json({"notes": found})

    def send_response(self, code: int, message: str | None = None) -> None:
        self._answered = True
        super().send_response(code, message)

    def _stream_start(self) -> None:
        self._streaming = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _stream_line(self, payload: dict) -> bool:
        """Send one line. False once the page has gone (Stop, or the tab closed)."""
        if getattr(self, "_gone", False):
            return False
        try:
            self.wfile.write(json.dumps(payload).encode() + b"\n")
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            self._gone = True
            return False

    def _same_origin(self) -> bool:
        # A page from another address must not be able to read or change files.
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host", ""):
            self._send_json({"error": "requests from other sites are refused"}, status=403)
            return False
        return True

    def _workspace(self, method: str) -> bool:
        parts = urlparse(self.path)
        if parts.path not in (WORKSPACE, WORKSPACE + "/file", WORKSPACE + "/browse"):
            return False
        query = parse_qs(parts.query)
        try:
            if method == "GET" and parts.path.endswith("/browse"):
                self._send_json(workspace.browse(query.get("path", [""])[0]))
            elif method == "GET" and parts.path == WORKSPACE:
                self._send_json(workspace.listing(query.get("root", [""])[0]))
            elif method == "GET":
                self._send_json(workspace.read(query.get("root", [""])[0], query.get("path", [""])[0]))
            elif method == "PUT" and parts.path.endswith("/file"):
                payload = self._body(MAX_BODY)
                self._send_json(workspace.write(
                    payload.get("root"), payload.get("path"), payload.get("text"), payload.get("version")))
            elif method == "POST" and parts.path.endswith("/file"):
                payload = self._body(MAX_BODY)
                self._send_json(workspace.create(payload.get("root"), payload.get("path"), payload.get("text", "")), status=201)
            elif method == "DELETE" and parts.path.endswith("/file"):
                self._send_json(workspace.remove(query.get("root", [""])[0], query.get("path", [""])[0]))
            else:
                self._send_json({"error": "not found"}, status=404)
        except workspace.Conflict as error:
            self._send_json({"error": str(error), "conflict": True}, status=409)
        except workspace.MissingFile as error:
            self._send_json({"error": str(error), "missing": True}, status=404)
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
        return True

    def _chat_id(self) -> str:
        return self.path.split("?", 1)[0].rsplit("/", 1)[1]

    def _body(self, limit: int) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("body length is not valid") from error
        if length <= 0 or length > limit:
            raise ValueError("body is missing or too large")
        try:
            payload = json.loads(self.rfile.read(length).decode())
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("body is not JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    def _read_chat(self) -> tuple[str, list[dict], str]:
        payload = self._body(MAX_BODY)
        model = payload.get("model")
        messages = payload.get("messages")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model is required")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages are required")
        cleaned = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("each message needs a role and content")
            role = message.get("role")
            content = message.get("content")
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                raise ValueError("each message needs a role and content")
            if role == "assistant" and (thinking.OPEN in content or thinking.CLOSE in content
                                        or thinking.GEMMA_OPEN in content):
                content = thinking.without_thinking(content)
            entry = {"role": role, "content": content}
            images = message.get("images")
            if images is not None:
                if not isinstance(images, list) or not all(isinstance(i, str) for i in images):
                    raise ValueError("images must be a list of base64 strings")
                if images:
                    entry["images"] = images
            files = message.get("files")
            if files is not None:
                if not isinstance(files, list) or not all(
                        isinstance(f, dict) and isinstance(f.get("name"), str) and isinstance(f.get("text"), str)
                        for f in files):
                    raise ValueError("files must be a list of names and texts")
                if files:
                    entry["files"] = [{"name": f["name"][:200], "text": f["text"]} for f in files]
            summary = store.clean_summary(message.get("contextSummary"))
            if summary:
                entry["contextSummary"] = summary
            usage = store.clean_usage(message.get("usage"))
            if usage:
                entry["usage"] = usage
            cleaned.append(entry)
        keep_alive = payload.get("keep_alive", KEEP_ALIVE)
        if not isinstance(keep_alive, str) or not keep_alive.strip():
            raise ValueError("keep_alive must be a duration such as 5m")
        question = payload.get("question")
        self._question = question if isinstance(question, str) else cleaned[-1]["content"]
        self._rules = payload.get("rules")
        self._editor = payload.get("editor") is True
        self._editor_workspace = self._editor and payload.get("editor_workspace") is True
        return model.strip(), cleaned, keep_alive.strip()

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "private, max-age=31536000, immutable")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send_json({"error": "page is missing"}, status=500)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        # Always ask again, so an updated page is picked up on the next reload.
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def log_request(self, code="-", size="-") -> None:
        # The page asks for its state every few seconds; only what went wrong is worth a line.
        if str(getattr(code, "value", code)).isdigit() and int(getattr(code, "value", code)) >= 400:
            super().log_request(code, size)


for _verb in ("GET", "PUT", "PATCH", "DELETE", "POST"):
    setattr(Handler, "do_" + _verb, _guarded(getattr(Handler, "do_" + _verb)))


def _stop_on_signal(*_args) -> None:
    raise KeyboardInterrupt


def main() -> None:
    # A helper that is told to stop must not leave a worker holding its model in memory.
    signal.signal(signal.SIGTERM, _stop_on_signal)
    moved = store.move_old_home()
    if moved:
        print(moved, flush=True)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    stopping = threading.Event()
    KEEPER.watch(running, unload, stopping, on_unload=router.forget)
    indexer.everything()
    print(f"HikariLM at http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        stopping.set()
        search_server.stop()
        engine.unload()
        server.server_close()
