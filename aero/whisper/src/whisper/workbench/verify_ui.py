"""Responsive forms for the benchmark and airfoil verification workspaces."""
from tkinter import ttk

from .cfd_form_ui import ParameterPage, WrappingRow, bind_parameter_scrolling


class VerifyPage(ParameterPage):
    """Use the Analyze section layout and keep keyboard focus in view."""
    def __init__(self, parent):
        super().__init__(parent, two_columns_at=900)

    def destroy(self):
        super().destroy()
        # Children retain their master. Break page cycles on the Tk thread
        # before a subsequent solver worker can collect the old interpreter.
        self.groups.clear()
        self.form = self.canvas = self.scrollbar = None

    def group(self, title, row, column=0, span=1):
        group = ttk.LabelFrame(self.form, text=title, style="Whisper.Verify.TLabelframe", padding=(10, 6, 10, 9))
        self.add(group, row, column, span)
        return group

    def finish(self):
        bind_parameter_scrolling(self.canvas, self.scrollbar, reveal=self._reveal)

    def _reveal(self, event):
        height = self.canvas.winfo_height()
        y = event.widget.winfo_rooty() - self.canvas.winfo_rooty()
        bottom = y + event.widget.winfo_height()
        if y < 0 or bottom > height:
            delta = y - 6 if y < 0 else bottom - height + 6
            self.canvas.yview_moveto((self.canvas.canvasy(0) + delta) / max(1, self.form.winfo_height()))


def note(parent, text="", *, variable=None):
    options = {"textvariable": variable} if variable is not None else {"text": text}
    label = ttk.Label(parent, justify="left", wraplength=450, **options)
    label.pack(fill="x", pady=3)
    label.bind("<Configure>", lambda event: fit_label(label, event.width), add="+")
    return label


def fit_label(label, width):
    width = max(40, width - 4)
    if int(label.cget("wraplength") or 0) != width:
        label.configure(wraplength=width)


def field(parent, title, variable, *, choices=(), browse=None, width=18):
    row = ttk.Frame(parent)
    row.pack(fill="x", pady=3)
    row.columnconfigure(1, weight=1)
    ttk.Label(row, text=title, width=19, wraplength=145).grid(row=0, column=0, sticky="w", padx=(0, 6))
    if choices:
        widget = ttk.Combobox(row, textvariable=variable, values=choices, width=width, state="readonly")
    else:
        widget = ttk.Entry(row, textvariable=variable, width=width)
    widget.grid(row=0, column=1, sticky="ew")
    if browse:
        ttk.Button(row, text="Browse…", command=browse).grid(row=0, column=2, padx=(6, 0))
    return widget


def actions(parent, *items):
    row = WrappingRow(parent)
    row.pack(fill="x", pady=(4, 1))
    return {label: row.add(ttk.Button(row, text=label, command=method)) for label, method in items}


def scroll_table(parent, columns, height=4):
    frame = ttk.Frame(parent)
    frame.pack(fill="both", expand=True, pady=4)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    table = ttk.Treeview(frame, columns=[key for key, _, _ in columns],
                         show="headings", height=height, selectmode="browse")
    for key, label, width in columns:
        table.heading(key, text=label)
        table.column(key, width=width, minwidth=width, stretch=True)
    vertical = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
    horizontal = ttk.Scrollbar(frame, orient="horizontal", command=table.xview)
    table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    table.grid(row=0, column=0, sticky="nsew")
    vertical.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    return table
