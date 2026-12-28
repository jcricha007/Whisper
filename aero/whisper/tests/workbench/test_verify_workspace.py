"""Verification tasks stay reachable in the hosted and standalone layouts."""
import time
import weakref
from types import SimpleNamespace
from tkinter import ttk

from test_cfd_study_setup import root, ui
from whisper.workbench.qualification_ui import QualificationFrame


def labels(book):
    return [book.tab(tab, "text") for tab in book.tabs()]


def test_benchmarks_reflow_and_leave_the_selection_unchanged(root, ui):
    panel = ui.qualification_frame
    book = panel.benchmark_notebook
    assert labels(book) == ["References", "Wedge", "Flat plate", "M6 layers", "M6 flow", "M6 meshes"]
    ui.container.pack(fill="both", expand=True)
    ui.notebook.select(panel)
    root.deiconify()
    try:
        for width, columns in ((1360, 2), (980, 1)):
            root.geometry(f"{width}x760")
            for tab in book.tabs():
                book.select(tab)
                root.update()
                page = book.nametowidget(tab)
                assert page._columns == columns
                assert page.groups
                for group, *_ in page.groups:
                    assert group.winfo_x() + group.winfo_width() <= page.form.winfo_width()
        book.select(0)
        root.update()
        page = book.nametowidget(book.select())
        group = page.groups[0][0]
        combo = next(w for row in group.winfo_children() for w in row.winfo_children()
                     if isinstance(w, ttk.Combobox))
        selection = combo.get()
        combo.event_generate("<MouseWheel>", delta=-120)
        root.update()
        assert combo.get() == selection
    finally:
        root.withdraw()


def test_dispose_benchmark_pages_without_waiting_for_worker_gc(root):
    frame = QualificationFrame(root, SimpleNamespace())
    refs = [weakref.ref(page) for page in frame.benchmark_notebook.winfo_children()]
    refs.append(weakref.ref(frame))
    frame.destroy()
    del frame
    assert all(ref() is None for ref in refs)


def test_task_details_open_on_completion_and_can_be_hidden(root, ui):
    panel = ui.qualification_frame
    assert not panel.details.frame.winfo_manager()
    assert panel.stop_button.instate(["disabled"])
    panel.task(lambda: {"measurement": 123})
    assert panel.stop_button.instate(["!disabled"])
    deadline = time.monotonic() + 5
    while panel.running and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    assert panel.stop_button.instate(["disabled"])
    assert "measurement" in panel.details.get("1.0", "end")
    assert panel.details.frame.winfo_manager() == "pack"
    panel.details_button.invoke()
    assert not panel.details.frame.winfo_manager()


def test_study_pages_reuse_the_live_case_and_keep_the_log(ui, root):
    ui.dimension.set("3D")
    ui._refresh_tabs()
    ui.run3d_frame.mesh.set("keep.su2")
    for study in (ui.mesh_study_frame, ui.study_frame):
        ui.notebook.select(study)
        expected = ["Setup"] + ([] if study.mesh_only else ["Data & fit"])
        assert labels(study.tabs) == expected + ["Accuracy", "Limits", "Progress & results", "Run log"]
        study.dimension_button.invoke()
        root.update()
        assert ui.dimension.get() == "2D"
        assert study.dimension_button.instate(["disabled"])
        assert ui._run3d_variables["mesh"].get() == "keep.su2"
        files = study.data_tab.groups[0][0]
        inputs = [w for row in files.winfo_children() for w in row.winfo_children()
                  if isinstance(w, ttk.Entry)]
        for entry, var in zip(inputs, (ui.airfoil_file, ui.run_su2_executable, study.output), strict=True):
            assert str(entry.cget("textvariable")) == str(var)
        study._log("iteration 12")
        study.tabs.select(study.log_tab)
        assert "iteration 12" in study.console.get("1.0", "end")
        study.tabs.select(study.results_tab)
        assert "iteration 12" in study.console.get("1.0", "end")
