"""Owned branding is packaged, readable, and cannot recolor a host sibling."""
import hashlib
import struct
import tkinter as tk
from tkinter import ttk

import pytest
from pathlib import Path
import importlib.util

# The identity module is UI-toolkit lazy and independent of native solver imports.
spec = importlib.util.spec_from_file_location("whisper_branding", Path(__file__).parents[1] / "src/whisper/branding.py")
branding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(branding)


def test_selected_logo_and_provenance():
    data = branding.LOGO.read_bytes()
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    assert struct.unpack('>II', data[16:24]) == branding.LOGO_SIZE
    assert hashlib.sha256(data).hexdigest() == '0a67bf876cec4e3fa444301e242d926cdb09a6c912abb63cc7d73f7f0e25927b'


def luminance(color):
    channels = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels]
    return sum(v*w for v,w in zip(linear, (.2126, .7152, .0722)))


@pytest.mark.parametrize('foreground,background', [
    (branding.TEXT, branding.BACKGROUND), (branding.MUTED, branding.PANEL),
    (branding.ACCENT, branding.BACKGROUND), (branding.TEXT, branding.SELECTED),
])
def test_text_contrast(foreground, background):
    a, b = sorted((luminance(foreground), luminance(background)))
    assert (b + .05) / (a + .05) >= 4.5


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f'Actual Tk display required: {exc}')
    yield root
    root.destroy()


def test_tk_subtree_isolation_and_state(root):
    style = ttk.Style(root)
    theme = style.theme_use()
    sibling = ttk.Button(root, text='SKYFALL')
    frame = ttk.Frame(root)
    button = ttk.Button(frame, text='Run', state='disabled')
    selected = ttk.Notebook(frame)
    page = ttk.Frame(selected)
    selected.add(page, text='Results')
    selected.select(page)
    # Widget creation can normalize Tcl option types; capture after setup.
    old = style.configure('TButton')
    branding.apply_tk_brand(frame)
    branding.apply_tk_brand(frame)
    assert style.theme_use() == theme
    assert style.configure('TButton') == old
    assert sibling.cget('style') == ''
    assert button.cget('style') == 'Whisper.TButton'
    assert button.instate(['disabled'])
    assert selected.select() == str(page)
    assert str(frame.cget('style')) == 'Whisper.TFrame'


def test_logo_fallback_and_real_image(root, tmp_path, monkeypatch):
    image = branding.load_logo(root)
    assert image is not None
    assert image.width() <= 120 and image.height() <= 88
    monkeypatch.setattr(branding, 'LOGO', tmp_path / 'missing.png')
    assert branding.load_logo(root) is None
    branding.LOGO.write_bytes(b'corrupt')
    assert branding.load_logo(root) is None




def test_oriented_native_controls(root):
    frame = ttk.Frame(root)
    frame.pack(fill='both', expand=True)
    controls = []
    for orientation in ('vertical', 'horizontal'):
        for cls in (ttk.Scrollbar, ttk.Scale, ttk.Panedwindow, ttk.Progressbar):
            widget = cls(frame, orient=orientation)
            widget.pack()
            controls.append(widget)
    branding.apply_tk_brand(frame)
    root.update_idletasks()
    assert all(widget.winfo_exists() for widget in controls)


def test_native_theme_uses_owned_drawable_elements(root):
    style = ttk.Style(root)
    if 'vista' in style.theme_names():
        style.theme_use('vista')
    theme = style.theme_use()
    frame = ttk.Frame(root)
    button = ttk.Button(frame, text='Run')
    entry = ttk.Entry(frame)
    entry.insert(0, 'Readable input')
    branding.apply_tk_brand(frame)
    assert style.theme_use() == theme
    layout = style.layout(button.cget('style'))
    assert layout[0][0].startswith('Whisper.')
    assert style.lookup(entry.cget('style'), 'fieldbackground') == branding.INSET
    assert entry.get() == 'Readable input'
