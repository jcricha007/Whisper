"""Saved-file transfers are independent of the active editor and solver jobs."""
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from whisper.exchange import EXTENSION, import_skyfall
from whisper.portable import BRIDGE, transfer


def install(app, bar, native_cases):
    """Use the workbench action provider for both the hosted and native controls."""
    root = app.toplevel
    project = tk.Menu(bar, tearoff=False)
    bar.add_cascade(label="Project", menu=project)
    project.add_command(label="Open session…", command=app._open_session)
    project.add_command(label="Save session", command=app._save_session)
    project.add_command(label="Save session as…", command=lambda: app._save_session(save_as=True))
    project.add_separator()
    project.add_command(label="SKYFALL and VALINOR copies…", command=lambda: Copies(root))

    app._skyfall_native_cases = native_cases

    def invoke(group, index):
        try:
            app._skyfall_workspace_invoke(group, index)
        except ValueError as exc:
            messagebox.showinfo("WHISPER", str(exc), parent=root)

    def update(menu, group):
        menu.delete(0, "end")
        for i, item in enumerate(group["items"]):
            menu.add_command(label=item["label"], state="normal" if item["enabled"] else "disabled",
                             command=lambda n=i: invoke(group["title"], n))

    for i, group in enumerate(app._skyfall_workspace_menus()):
        menu = tk.Menu(bar, tearoff=False)
        menu.configure(postcommand=lambda m=menu, n=i: update(m, app._skyfall_workspace_menus()[n]))
        update(menu, group)
        bar.add_cascade(label=group["title"], menu=menu)


class Copies(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("WHISPER project copies")
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.busy = False
        self.events = Queue()
        self.project = None
        self.snapshot = None
        self.history = [None]
        self.documents = []
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)
        self.message = tk.StringVar(value="Choose a project or create a copy from a saved session.")
        self.title_text = tk.StringVar(value="No VALINOR project selected")
        ttk.Label(self, text="Use saved files. Your open case stays unchanged.",
                  padding=10).grid(row=0, sticky="w")
        row = ttk.Frame(self)
        row.grid(row=1, sticky="w", padx=8)
        self.buttons = []
        for label, command in [("Import SKYFALL…", self.import_copy), ("New VALINOR…", lambda: self.copy("create")),
                               ("Inspect VALINOR…", self.inspect)]:
            self.button(row, label, command)
        ttk.Label(self, textvariable=self.title_text, padding=10).grid(row=2, sticky="w")
        self.versions = ttk.Combobox(self, state="readonly", values=["Current"])
        self.versions.grid(row=3, sticky="ew", padx=10)
        self.versions.current(0)
        self.versions.bind("<<ComboboxSelected>>", self.choose_version)
        self.items = ttk.Treeview(self, columns=("name", "version", "size", "id"), show="headings", height=7)
        for name, title, width in [("name", "WHISPER session", 245), ("version", "Sequence", 80),
                                   ("size", "Bytes", 98), ("id", "Document ID", 272)]:
            self.items.column(name, width=width)
            self.items.heading(name, text=title)
        self.items.grid(row=4, sticky="nsew", padx=10, pady=8)
        actions = ttk.Frame(self)
        actions.grid(row=5, sticky="w", padx=8)
        for operation, label in [("extract", "Extract session…"), ("add", "Add to copy…"), ("revise", "Revise in copy…")]:
            self.button(actions, label, lambda op=operation: self.copy(op))
        ttk.Label(self, textvariable=self.message, wraplength=670, padding=10).grid(row=6, sticky="w")
        self.items.bind("<<TreeviewSelect>>", lambda _: self.controls())
        self.controls()
        if not BRIDGE.is_file():
            self.message.set("SKYFALL import is available. For VALINOR, build the optional helper per integration/valinor/README.md.")

    def button(self, row, title, command):
        button = ttk.Button(row, text=title, command=command)
        button.pack(side="left", padx=3)
        self.buttons.append(button)

    def controls(self):
        selected = len(self.items.selection()) == 1
        current = self.project is not None and self.versions.current() == 0
        for button, enabled in zip(self.buttons, (True, BRIDGE.is_file(), BRIDGE.is_file(),
                                                  selected, current, current and selected)):
            button.configure(state="normal" if enabled and not self.busy else "disabled")
        self.versions.configure(state="disabled" if self.busy or not self.project else "readonly")

    def close(self):
        if self.busy:
            self.message.set("Wait for verification to finish before closing.")
        else:
            self.destroy()

    def task(self, work, done):
        if self.busy:
            return
        self.busy = True
        self.controls()
        self.message.set("Checking and copying saved files…")
        events = self.events

        def worker():
            try:
                events.put((work(), None))
            except Exception as exc:
                events.put((None, str(exc)))

        def poll():
            try:
                result, error = events.get_nowait()
            except Empty:
                self.after(80, poll)
                return
            self.busy = False
            if error is not None:
                self.message.set("Copy stopped. " + error)
                if self.project:
                    self.versions.current(self.loaded_index)
            else:
                done(result)
            self.controls()

        Thread(target=worker, name="WHISPER transfer").start()
        self.after(80, poll)

    def pick(self, suffix, *, save=False):
        dialog = filedialog.asksaveasfilename if save else filedialog.askopenfilename
        return dialog(parent=self, defaultextension=suffix, filetypes=[(suffix[1:], "*" + suffix)],
                      title="Choose a new filename" if save else "Choose a saved file")

    def import_copy(self):
        source = self.pick(".skyfall")
        if source and (target := self.pick(EXTENSION, save=True)):
            self.task(lambda: import_skyfall(source, target), lambda info: self.message.set(
                f"Open the new session in WHISPER. {target}" +
                (" A separate draft mesh remains in SKYFALL." if info["separate_mesh_draft"] else "")))

    def inspect(self):
        if path := self.pick(".valinor"):
            self.load(path, None)

    def choose_version(self, event):
        self.load(self.project, self.history[self.versions.current()])

    def load(self, path, revision):
        def display(result):
            self.project = path
            self.snapshot = result["snapshot"]
            self.title_text.set(Path(path).name + "    Generation " + str(result["generation"]))
            self.history = [None] + [r["id"] for r in result["history"]]
            self.versions.configure(values=["Current"] + [f"{r['name']}   {r['id']}" for r in result["history"]])
            self.loaded_index = self.history.index(revision)
            self.versions.current(self.loaded_index)
            self.items.delete(*self.items.get_children())
            self.documents = [d for d in result["documents"] if d["session"]]
            for d in self.documents:
                self.items.insert("", "end", iid=d["id"], values=(d["name"], d["sequence"], d["bytes"], d["id"]))
            self.message.set(f"{len(self.documents)} WHISPER sessions. Other documents stay in the project.")

        self.task(lambda: transfer("list", project=path, revision=revision), display)

    def copy(self, operation):
        selection = self.items.selection()
        args = {}
        if operation != "create":
            args.update(project=self.project, expected=self.snapshot)
        if operation in ("revise", "extract"):
            if len(selection) != 1:
                return
            args["document"] = selection[0]
        if operation == "extract":
            args["revision"] = self.history[self.loaded_index]
        else:
            args["session"] = self.pick(EXTENSION)
            if not args["session"]:
                return
        target = self.pick(EXTENSION if operation == "extract" else ".valinor", save=True)
        if target:
            self.task(lambda: transfer(operation, destination=target, **args),
                      lambda _: self.message.set(f"Verified copy saved to {target}. The original remains selected."))
