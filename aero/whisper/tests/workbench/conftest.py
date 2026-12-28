"""Independent assets and fail-fast unattended desktop tests."""
import pytest


@pytest.fixture
def study_assets(ui, tmp_path):
    source = tmp_path / 'airfoil.dat'
    source.write_text('Test airfoil\n1 0\n.5 .1\n0 0\n.5 -.1\n')
    ui.airfoil_file.set(str(source))
    ui.output_dir.set(str(tmp_path))
    ui.mesh_study_frame.output.set(str(tmp_path))
    ui.study_frame.output.set(str(tmp_path))


@pytest.fixture(autouse=True)
def no_unattended_dialogs(monkeypatch):
    from tkinter import messagebox, filedialog
    def unexpected(*args, **kwargs):
        raise AssertionError('Unexpected interactive dialog: ' + repr(args))
    for name in ('showerror', 'showwarning', 'showinfo', 'askyesno', 'askokcancel'):
        monkeypatch.setattr(messagebox, name, unexpected)
    for name in ('askopenfilename', 'asksaveasfilename', 'askdirectory'):
        monkeypatch.setattr(filedialog, name, unexpected)
