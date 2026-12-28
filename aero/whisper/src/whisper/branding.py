"""Application-owned approved identity; no SKYFALL runtime dependency."""
from pathlib import Path

BACKGROUND = '#141619'
PANEL = '#202328'
INSET = '#191c20'
TEXT = '#eceff2'
MUTED = '#b8bec6'
ACCENT = '#c6d0dc'
SELECTED = '#414c5a'
BORDER = '#555555'
LOGO = Path(__file__).parent / 'resources' / 'branding' / 'whisper.png'
LOGO_SIZE = (288, 200)


def load_logo(master, width=120, height=88):
    """No dependency on SKYFALL, global image cache, or project asset paths."""
    import math
    import tkinter as tk
    try:
        source = tk.PhotoImage(master=master, file=str(LOGO))
        if (source.width(), source.height()) != LOGO_SIZE:
            return None
        factor = max(1, math.ceil(source.width() / width), math.ceil(source.height() / height))
        return source.subsample(factor)
    except (OSError, tk.TclError):
        return None


def apply_tk_brand(parent):
    """Style only this widget subtree, never switch the shared interpreter theme.

    Prefixing the existing style preserves its layout and state maps. Root
    options, global fonts and unrelated application widgets remain unchanged.
    """
    from tkinter import ttk, TclError
    style = ttk.Style(parent)
    classes = ('TFrame', 'TLabel', 'TLabelframe', 'TLabelframe.Label',
               'TButton', 'TCheckbutton', 'TRadiobutton', 'TEntry', 'TSpinbox',
               'TCombobox', 'TNotebook', 'TNotebook.Tab', 'Treeview', 'Treeview.Heading',
               'TPanedwindow', 'TScrollbar')
    for cls in classes:
        name = 'Whisper.' + cls
        style.configure(name, background=BACKGROUND, foreground=TEXT,
                        bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    for cls in ('TEntry', 'TSpinbox', 'TCombobox', 'Treeview'):
        style.configure('Whisper.' + cls, fieldbackground=INSET, insertcolor=TEXT)
        style.map('Whisper.' + cls, fieldbackground=[('disabled', PANEL), ('readonly', INSET)],
                  foreground=[('disabled', MUTED), ('readonly', TEXT)])
    for cls in ('TButton', 'TCheckbutton', 'TRadiobutton', 'TNotebook.Tab'):
        style.configure('Whisper.' + cls, background=PANEL, focuscolor=ACCENT)
        style.map('Whisper.' + cls, background=[('disabled', PANEL), ('pressed', SELECTED), ('selected', SELECTED), ('active', '#202328')],
                  foreground=[('disabled', MUTED), ('active', ACCENT), ('selected', TEXT)])
    style.map('Whisper.Treeview', background=[('selected', SELECTED)], foreground=[('selected', TEXT)])
    style.configure('Whisper.TLabelframe.Label', foreground=ACCENT)

    # Native Windows elements ignore dark background tokens. Clone clam's
    # drawable elements into this application's namespace instead of switching
    # the interpreter theme (which would also restyle the host and siblings).
    def clone_layout(source, target):
        try:
            raw = style.tk.call('ttk::style', 'theme', 'settings', 'clam',
                                'ttk::style layout ' + source)
        except TclError:
            return

        def parse(raw):
            values = list(style.tk.splitlist(raw))
            result = []
            while values:
                element = values.pop(0)
                options = {}
                while values and str(values[0]).startswith('-'):
                    key, value = values[:2]
                    del values[:2]
                    options[str(key)[1:]] = parse(value) if key == '-children' else value
                owned = 'Whisper.' + str(element)
                if owned not in style.element_names():
                    style.element_create(owned, 'from', 'clam', element)
                result.append((owned, options))
            return result
        style.layout(target, parse(raw))

    for cls in classes:
        clone_layout(cls, 'Whisper.' + cls)
    # More separation between verification steps without changing host tabs.
    for cls in ('TNotebook', 'TNotebook.Tab', 'TLabelframe', 'TLabelframe.Label'):
        base, target = 'Whisper.' + cls, 'Whisper.Verify.' + cls
        clone_layout(cls, target)
        style.configure(target, **style.configure(base))
        style.map(target, **style.map(base))
    style.configure('Whisper.Verify.TNotebook.Tab', padding=(11, 6))
    style.configure('Whisper.Verify.TLabelframe.Label', font=('TkDefaultFont', 10, 'bold'),
                    foreground='#9ad4f5')

    # Tk prepends orientation before looking up these layouts.
    for cls in ('TScrollbar', 'TScale', 'TPanedwindow', 'TProgressbar'):
        for orientation in ('Horizontal', 'Vertical'):
            target = orientation + '.Whisper.' + cls
            clone_layout(orientation + '.' + cls, target)
            style.configure(target, background=PANEL, troughcolor=INSET,
                            bordercolor=BORDER, lightcolor=BORDER,
                            darkcolor=BORDER, arrowcolor=TEXT)

    # Keep the iteration budget legible against the dark trough, including on Vista.
    run_bar = 'Whisper.Run.Horizontal.TProgressbar'
    clone_layout('Horizontal.TProgressbar', run_bar)
    style.configure(run_bar, background='#67b7e3', lightcolor='#67b7e3', darkcolor='#67b7e3',
                    troughcolor='#303c48', bordercolor='#303c48', thickness=12)

    def visit(widget):
        if isinstance(widget, ttk.Widget) and 'style' in widget.keys():
            current = str(widget.cget('style')) or widget.winfo_class()
            if not current.startswith('Whisper.'):
                name = 'Whisper.' + current
                if current not in classes:
                    clone_layout(widget.winfo_class(), name)
                    style.configure(name, background=BACKGROUND, foreground=TEXT)
                widget.configure(style=name)
        # Native Text widgets are not touched through interpreter-wide options.
        elif widget.winfo_class() == 'Text':
            widget.configure(background=INSET, foreground=TEXT, insertbackground=TEXT,
                             selectbackground=SELECTED, selectforeground=TEXT)
        for child in widget.winfo_children():
            visit(child)
    visit(parent)



def brand_header(parent, subtitle):
    """Consistent identity strip without replacing application navigation."""
    import tkinter as tk
    frame = tk.Frame(parent, background=BACKGROUND, padx=12, pady=6)
    frame.pack(fill='x')
    image = load_logo(frame, width=100, height=52)
    label = tk.Label(frame, image=image, text='' if image else APP_NAME,
                     background=BACKGROUND, foreground=TEXT, font=('TkDefaultFont', 16, 'bold'))
    label.image = image
    label.pack(side='left')
    tk.Label(frame, text=subtitle, background=BACKGROUND, foreground=MUTED,
             padx=14, anchor='w').pack(side='left')
    if isinstance(parent, (tk.Tk, tk.Toplevel)) and image is not None:
        parent.iconphoto(False, image)
        parent._brand_icon = image
    return frame

APP_NAME = 'WHISPER'
