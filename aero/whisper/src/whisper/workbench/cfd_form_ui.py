"""Compact parameter rows with help attached to the title, used by 3D CFD forms."""
import tkinter as tk
from tkinter import ttk


def bind_parameter_scrolling(canvas, scrollbar, *, reveal=None):
    """Scroll over the form's children before combobox bindings edit values."""
    def scroll(event):
        if event.num == 4:
            units = -3
        elif event.num == 5:
            units = 3
        elif event.delta:
            delta = event.delta
            if canvas.tk.call("tk", "windowingsystem") != "aqua":
                delta = int(delta / 120) or (1 if delta > 0 else -1)
            units = -3 * delta
        else:
            return "break"
        if canvas.yview() != (0., 1.):
            canvas.yview_scroll(units, "units")
        return "break"

    # An inner recursive function captures itself, creating a cycle which also
    # retains scroll -> canvas -> Tk root after widgets are destroyed. Traverse
    # iteratively so service-thread GC cannot inherit a dead Tcl interpreter.
    pending = [canvas, scrollbar]
    while pending:
        widget = pending.pop()
        # Preserve native scrolling in data tables and multiline editors.
        if not isinstance(widget, (ttk.Treeview, tk.Text)):
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, scroll, add="+")
        if reveal and isinstance(widget, (ttk.Entry, ttk.Button, ttk.Checkbutton, ttk.Treeview, tk.Text)):
            widget.bind("<FocusIn>", reveal, add="+")
        pending.extend(widget.winfo_children())


class ParameterRow(ttk.Frame):
    def __init__(self, parent, label, variable, *, key, help_button, choices=None,
                 browse=None, toggle=False):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.title = ttk.Frame(self)
        self.title.grid(row=0, column=0, sticky="w", pady=(5, 2))
        if toggle:
            self.widget = ttk.Checkbutton(self.title, text=label, variable=variable)
            self.widget.pack(side="left")
        else:
            self.label = ttk.Label(self.title, text=label, wraplength=330, justify="left")
            self.label.pack(side="left")
        help_button(self.title, key, 0, column=None)
        if not toggle:
            self.controls = ttk.Frame(self)
            self.controls.grid(row=1, column=0, sticky="ew", pady=(0, 5))
            self.controls.columnconfigure(0, weight=1)
            self.widget = (ttk.Combobox(self.controls, textvariable=variable, values=choices, state="readonly")
                           if choices else ttk.Entry(self.controls, textvariable=variable))
            self.widget.grid(row=0, column=0, sticky="ew")
            if browse:
                self.browse = ttk.Button(self.controls, text="Browse…", command=browse)
                self.browse.grid(row=0, column=1, padx=(6, 0))

    def use_inline_layout(self):
        """Opt in to aligned label/value rows, stacking on small panels."""
        if getattr(self, "_inline_enabled", False):
            return
        self._inline_enabled = True
        self._inline = None
        self.bind("<Configure>", self._layout_inline, add="+")
        self._layout_inline()

    def _layout_inline(self, _event=None):
        if not hasattr(self, "controls"):
            self.title.grid_configure(pady=3)
            return
        inline = self.winfo_width() >= 440
        if inline == self._inline:
            return
        self._inline = inline
        self.columnconfigure(0, weight=0 if inline else 1, minsize=220 if inline else 0)
        self.columnconfigure(1, weight=1 if inline else 0)
        self.label.configure(wraplength=180 if inline else 330)
        self.title.grid_configure(row=0, column=0, sticky="w", pady=3 if inline else (5, 2))
        self.controls.grid_configure(row=0 if inline else 1, column=1 if inline else 0,
                                     padx=(8, 0) if inline else 0, pady=3 if inline else (0, 5))


class ParameterPage(ttk.Frame):
    """Scrollable sections with two columns when the window has room."""
    def __init__(self, parent, *, two_columns_at=1040):
        super().__init__(parent)
        self.two_columns_at = two_columns_at
        self.canvas = tk.Canvas(self, highlightthickness=0, yscrollincrement=24)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.form = ttk.Frame(self.canvas, padding=6)
        self.window = self.canvas.create_window((0, 0), window=self.form, anchor="nw")
        self.groups = []
        self._columns = None
        self.form.bind("<Configure>", self._scrollregion)
        self.canvas.bind("<Configure>", self._resize)
        self.bind("<Map>", self._theme, add="+")
        self.bind("<<ThemeChanged>>", self._theme, add="+")
        self._theme()

    def _theme(self, _event=None):
        style_name = self.form.cget("style") or "TFrame"
        self.canvas.configure(background=ttk.Style(self).lookup(style_name, "background") or self.winfo_toplevel().cget("background"))

    def add(self, widget, row, column=0, span=1):
        self.groups.append((widget, row, column, span))
        widget.grid(row=row, column=column, columnspan=span, sticky="new", padx=4, pady=5)
        self._columns = None

    def _resize(self, event):
        self._theme()
        self.canvas.itemconfigure(self.window, width=event.width)
        columns = 2 if event.width >= self.two_columns_at else 1
        if columns == self._columns:
            self._scrollregion()
            return
        self._columns = columns
        self.form.columnconfigure(0, weight=1, uniform="run-section" if columns == 2 else "")
        self.form.columnconfigure(1, weight=1 if columns == 2 else 0,
                                  uniform="run-section" if columns == 2 else "")
        for index, (widget, row, column, span) in enumerate(sorted(self.groups, key=lambda item: item[1:3])):
            visible = bool(widget.winfo_manager())
            widget.grid_configure(row=row if columns == 2 else index,
                                  column=column if columns == 2 else 0,
                                  columnspan=span if columns == 2 else 1)
            if not visible:
                widget.grid_remove()
        # A form may become shorter after changing columns or flow model.
        self._scrollregion()

    def _scrollregion(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))


def section(parent, title, row, column=0, span=1):
    frame = ttk.LabelFrame(parent, text=title, padding=10)
    frame.grid(row=row, column=column, columnspan=span, sticky="new", padx=4, pady=5)
    frame.columnconfigure(0, weight=1)
    return frame


class WrappingRow(ttk.Frame):
    """A compact row that wraps controls and full labels at the available width."""
    def __init__(self, parent):
        super().__init__(parent)
        self.items = []
        self.timer = None
        self.bind("<Configure>", self.reflow, add="+")
        self.bind("<Map>", self.reflow, add="+")
        self.bind("<Destroy>", self._destroyed, add="+")

    def add(self, widget, *, gap=5, align_right=False):
        self.items.append((widget, gap, align_right))
        widget.bind("<Configure>", self.reflow, add="+")
        self.reflow()
        return widget

    def reflow(self, *_):
        if self.timer is None:
            self.timer = self.after_idle(self._layout)

    def _layout(self):
        self.timer = None
        width = self.winfo_width()
        if width <= 1:
            return  # Hidden notebook pages do not yet have usable geometry.
        rows, row, used = [], [], 0
        for widget, gap, align_right in self.items:
            if isinstance(widget, ttk.Label):
                variable = widget.cget("textvariable")
                text = widget.getvar(variable) if variable else widget.cget("text")
                if not text:
                    widget.place_forget()
                    continue
                limit = min(width, 320) if widget is self.items[0][0] else width
                if int(widget.cget("wraplength") or 0) != limit:
                    widget.configure(wraplength=limit)
            wanted = min(width, widget.winfo_reqwidth())
            spacing = gap if row else 0
            if row and used + spacing + wanted > width:
                rows.append((row, used))
                row, used, spacing = [], 0, 0
            row.append((widget, spacing, wanted, align_right))
            used += spacing + wanted
        if row:
            rows.append((row, used))
        y = 0
        for row, used in rows:
            height = max(widget.winfo_reqheight() for widget, *_ in row)
            x, aligned = 0, False
            for widget, gap, wanted, align_right in row:
                if align_right and not aligned:
                    x += width - used
                    aligned = True
                x += gap
                widget.place(x=x, y=y + (height-widget.winfo_reqheight())//2,
                             width=wanted, height=widget.winfo_reqheight())
                x += wanted
            y += height + 3
        self.configure(height=max(1, y))

    def _destroyed(self, event):
        if event.widget is self:
            if self.timer is not None:
                self.after_cancel(self.timer)
            self.items.clear()

