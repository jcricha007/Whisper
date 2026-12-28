"""Layout contracts; display tests require a real native Tk session."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk

import pytest

spec = importlib.util.spec_from_file_location('workspace_layout', Path(__file__).parents[1] / 'src/whisper/workbench/workspace_layout.py')
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


class Panes:
    def __init__(self, width):
        self.width = width
        self.positions = [215, width-210]
    def winfo_width(self):
        return self.width
    def sashpos(self, index, value=None):
        if value is not None:
            self.positions[index] = value
        return self.positions[index]


@pytest.mark.parametrize('width', [320, 640, 1000, 1920])
def test_reset_keeps_center_space(width):
    fake = SimpleNamespace(panes=Panes(width), context_visible=True)
    layout.WorkspaceLayout.reset_layout(fake)
    left, right = fake.panes.positions
    assert 0 < left < right < width
    assert right-left >= 80


def test_keyboard_resize_is_bounded():
    fake = SimpleNamespace(panes=Panes(1000), context_visible=True)
    layout.WorkspaceLayout.resize_navigation(fake, 9999)
    assert fake.panes.positions[0] == 710
    layout.WorkspaceLayout.resize_navigation(fake, -9999)
    assert fake.panes.positions[0] == 80
    fake.context_visible = False
    layout.WorkspaceLayout.resize_navigation(fake, 9999)
    assert fake.panes.positions[0] == 920


@pytest.fixture
def workspace():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f'Native Tk display required: {exc}')
    root.geometry('1100x650')
    status = tk.StringVar(root, 'Ready')
    session = tk.StringVar(root, 'Session not saved')
    dimension = tk.StringVar(root, '2D')
    shell = layout.WorkspaceLayout(root, status=status, session=session, dimension=dimension)
    shell.pack(fill='both', expand=True)
    root.update()
    yield root, shell, status, session, dimension
    root.destroy()


def test_repeated_context_toggle_preserves_content(workspace):
    root, shell, *_ = workspace
    entry = ttk.Entry(shell.content)
    entry.insert(0, 'unsaved working value')
    entry.pack()
    for _ in range(4):
        shell.context_button.invoke()
        root.update()
        assert len(shell.panes.panes()) == 3
        shell.context_button.invoke()
        root.update()
        assert len(shell.panes.panes()) == 2
    assert entry.get() == 'unsaved working value'
    assert shell.context_button.cget('text') == 'Show context'


def test_status_remains_visible_with_large_page_and_details(workspace):
    root, shell, status, *_ = workspace
    ttk.Frame(shell.content, width=1500, height=1200).pack(fill='both', expand=True)
    for width, height in [(1100, 650), (800, 500), (1400, 850)]:
        root.geometry(f'{width}x{height}')
        for _ in range(2):
            shell.detail_button.invoke()
            root.update()
            assert shell.status_label.winfo_viewable()
            assert shell.status_label.winfo_rooty() + shell.status_label.winfo_height() <= root.winfo_rooty()+root.winfo_height()
    status.set('Updated solver status')
    assert shell.status_label.cget('text') == 'Updated solver status'


def test_layout_has_no_global_keyboard_binding(workspace):
    root, shell, *_ = workspace
    before = root.bind_all('<space>')
    shell.toggle_context()
    shell.toggle_details()
    assert root.bind_all('<space>') == before
    assert shell.detail_button.cget('takefocus') != '0'


def test_destroy_before_idle_is_clean(workspace):
    root, *_ = workspace
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    for _ in range(3):
        shell = layout.WorkspaceLayout(root, status=tk.StringVar(root), session=tk.StringVar(root), dimension=tk.StringVar(root))
        shell.destroy()
    root.update()
    assert not errors


def test_destroy_after_context_show_before_map_is_clean(workspace):
    root, shell, *_ = workspace
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    shell.toggle_context()
    assert shell.context_visible and str(shell.context) in tuple(map(str, shell.panes.panes()))
    shell.destroy()
    root.update()
    assert not errors


def test_actual_cfd_workflow_context_and_page_state(workspace):
    root, shell, *_ = workspace
    shell.destroy()
    from whisper.workbench.cfd_ui import CfdUI
    ui = CfdUI(root, standalone=False)
    root.update()
    for page in (ui.mesh_tab, ui.run_tab, ui.project_frame, ui.view_tab):
        ui.notebook.select(page)
        root.update()
        assert ui.workspace_layout.workflow.get() == ui.notebook.tab(page, 'text')
    ui.dimension.set('3D')
    ui.session_label.set('User session')
    for _ in range(3):
        ui.workspace_layout.toggle_context()
        ui.workspace_layout.toggle_details()
        root.update()
    assert ui.dimension.get() == '3D'
    assert ui.session_label.get() == 'User session'
    assert ui.notebook.select() == str(ui.view_tab)


def test_context_keyboard_resize_is_bounded():
    fake = SimpleNamespace(panes=Panes(1000), context_visible=True)
    layout.WorkspaceLayout.resize_context(fake, 9999)
    assert fake.panes.positions[1] == 920
    layout.WorkspaceLayout.resize_context(fake, -9999)
    assert fake.panes.positions[1] == 295
    fake.context_visible = False
    layout.WorkspaceLayout.resize_context(fake, 100)
    assert fake.panes.positions[1] == 295


def test_keyboard_navigation_scrolls_last_workflow_into_view(workspace):
    root, shell, *_ = workspace
    buttons = []
    for index in range(30):
        button = tk.Button(shell.navigation, text=f'Workflow {index}')
        button.pack(fill='x')
        buttons.append(button)
    root.geometry('980x500')
    root.update()
    shell.reveal_navigation(buttons[-1])
    root.update()
    last = buttons[-1]
    assert last.winfo_rooty() >= shell.navigation_canvas.winfo_rooty()
    assert last.winfo_rooty()+last.winfo_height() <= shell.navigation_canvas.winfo_rooty()+shell.navigation_canvas.winfo_height()+1
    shell.reveal_navigation(buttons[0])
    root.update()
    assert buttons[0].winfo_rooty() >= shell.navigation_canvas.winfo_rooty()


def test_compact_context_toggle_remains_reachable(workspace):
    root, shell, *_ = workspace
    for width, height in [(980, 500), (1180, 720)]:
        root.geometry(f'{width}x{height}')
        root.update()
        assert len(shell.panes.panes()) == 2
        assert shell.context_button.winfo_viewable()
        assert shell.context_button.winfo_rootx()+shell.context_button.winfo_width() <= root.winfo_rootx()+root.winfo_width()
        shell.context_button.invoke()
        root.update()
        assert shell.context.winfo_viewable()
        assert shell.context.winfo_width() >= 80
        assert all(not b.instate(['disabled']) for b in shell.context_resize_buttons)
        original = shell.context.winfo_width()
        shell.context_resize_buttons[1].invoke()
        root.update()
        assert shell.context.winfo_width() > original
        shell.context_button.invoke()
        root.update()
        assert all(b.instate(['disabled']) for b in shell.context_resize_buttons)
