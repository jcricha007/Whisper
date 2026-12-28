"""Desktop client for frozen, resumable saved-mesh flow-budget studies."""

import os
import tkinter as tk
from functools import partial
from pathlib import Path
from tkinter import filedialog, ttk
from .verify_ui import VerifyPage, actions, field, note, scroll_table

from whisper.qualification import wing_flow_study as service
from whisper.qualification.wing_flow import inspect_wing_flow
from whisper.qualification.wing_readiness import review_wing_readiness
from .wing_flow_ui import WingFlowPane
from .wing_ui import show_readiness, stage_progress


def selected_flow(root, name):
    """Resolve only the current admitted attempt, after fresh full study replay."""
    report = service.inspect_wing_flow_study(root)
    row = next((row for row in report['cases'] if row['name'] == name), None)
    if row is None or row['status'] != 'captured' or not row.get('capture'):
        raise ValueError('The selected budget has no current captured flow. Complete its pending retry first.')
    path = Path(root) / row['capture']
    return path, inspect_wing_flow(path)


def study_histories(root):
    report = service.inspect_wing_flow_study(root)
    histories = []
    for row in report['cases']:
        if row['status'] == 'captured' and row.get('capture'):
            histories.append((f"{row['iterations']} iterations", inspect_wing_flow(Path(root) / row['capture'])))
    if not histories:
        raise ValueError('Capture at least one current budget before plotting. Pending retries do not reuse older attempts.')
    return histories


class WingFlowStudyPane(VerifyPage):
    def __init__(self, parent, owner):
        super().__init__(parent)
        self.owner = owner
        self.path = self.report = None
        self.readonly = False
        from .workspace_paths import path_field
        self.source = path_field(getattr(owner, "host", None), "m6_mesh", self)
        self.budgets = tk.StringVar(master=self, value='1000,2000,4000')
        self.timeout = tk.StringVar(master=self, value='3600')
        self.diagnostic = tk.BooleanVar(master=self, value=False)
        self.summary = tk.StringVar(master=self, value='Prepare a study from one saved mesh, or open a working study / snapshot.')
        inputs = self.group("M6 flow budgets · saved mesh", 0, span=2)
        field(inputs, "Saved mesh", self.source, browse=self.browse)
        field(inputs, "Iteration budgets", self.budgets)
        field(inputs, "Timeout per run (s)", self.timeout)
        note(inputs, "Enter ascending budgets separated by commas. Each solve starts at time zero on the same mesh.")
        ttk.Checkbutton(inputs, text="Investigate blocked mesh checks in diagnostic mode",
                        variable=self.diagnostic).pack(anchor="w", pady=4)
        if os.name == "nt":
            note(inputs, "Run native cases in Linux or WSL. Prepare, import and review results here.")
        study = self.group("Study controls", 1)
        self.buttons = actions(study, ("Prepare study", self.prepare), ("Open study / snapshot", self.open),
                               ("Refresh evidence", self.refresh))
        self.buttons.update(actions(study, ("Run next budget", self.advance), ("Cancel pending", self.cancel_pending),
                                    ("Recover interruption", self.recover)))
        if os.name == "nt":
            self.buttons["Run next budget"].state(["disabled"])
        compare = self.group("Compare results", 1, 1)
        self.buttons.update(actions(compare, ("Plot current histories", self.plot),
                                    ("Compare current budgets", self.compare), ("Export snapshot + CSV", self.export)))
        results = self.group("Budget results", 2, span=2)
        note(results, variable=self.summary)
        self.table = scroll_table(results, [
            ("iterations", "Iterations", 100), ("status", "Status", 105), ("attempts", "Attempts", 80),
            ("execution", "Execution", 110), ("cd", "CD", 95), ("cl", "CL", 95), ("cm", "CM", 95)], height=6)
        self.buttons.update(actions(results, ("Import selected budget", self.import_case),
                                    ("Retry selected budget", self.retry), ("Review selected readiness", self.readiness)))
        self.finish()
        self.table.bind('<<TreeviewSelect>>', self.selected)
        self.bind('<Destroy>', self.destroyed, add='+')

    def available(self, *, write=False):
        if self.owner is None or self.owner.closed or self.owner.running:
            return False
        if write and (self.path is None or self.readonly):
            self.owner.message.set('Open a working flow study first. Portable snapshots are read-only.')
            return False
        return True

    def show(self, path, report):
        if self.owner is None or self.owner.closed:
            return
        previous = self.table.selection()
        self.path, self.report = Path(path), report
        self.readonly = (self.path / 'receipt.json').exists()
        self.table.delete(*self.table.get_children())
        for row in report['cases']:
            flow = row.get('flow') or {}
            history = flow.get('history') or (flow.get('native') or {}).get('history') or {}
            means = history.get('tail_mean') or {}
            self.table.insert('', 'end', iid=row['name'], values=(row['iterations'], row['status'], row['attempts'], row.get('execution','not_acquired'),
                *(f'{means[key]:.8g}' if key in means else '' for key in ('cd','cl','cm'))))
        if previous and previous[0] in self.table.get_children():
            self.table.selection_set(previous[0])
        self.summary.set(f"{self.path}\n{report['captured_cases']}/{report['total_cases']} current captures; study {report['status']}. "
                         'Numerical qualification blocked; physical validation not assessed.')

    def browse(self):
        if self.available():
            path = filedialog.askdirectory(parent=self, title='Sealed mesh-only M6 capture')
            if path:
                self.source.set(path)

    def prepare(self):
        if not self.available():
            return
        try:
            if not self.source.get().strip():
                raise ValueError('Choose a saved mesh first.')
            plan = service.WingFlowStudyPlan(iterations=[int(v.strip()) for v in self.budgets.get().split(',')],
                stage_timeout_seconds=int(self.timeout.get()), diagnostic=self.diagnostic.get())
        except ValueError as exc:
            self.owner.message.set(str(exc))
            return
        output = self.owner.output('New frozen flow-budget study')
        if output:
            self.owner.task(partial(service.prepare_wing_flow_study, self.source.get(), plan, output, cancel=self.owner.cancel), partial(self.show, output))

    def open(self):
        if self.available():
            path = filedialog.askdirectory(parent=self, title='Working flow study or sealed snapshot')
            if path:
                self.owner.task(partial(service.inspect_wing_flow_study, path), partial(self.show, path))

    def refresh(self):
        if self.available() and self.path:
            self.owner.task(partial(service.inspect_wing_flow_study, self.path), partial(self.show, self.path))

    def name(self):
        selected = self.table.selection()
        if not selected:
            self.owner.message.set('Select an iteration budget first.')
            return None
        return selected[0]

    def advance(self):
        if self.available(write=True) and os.name != 'nt':
            self.owner.task(partial(service.advance_wing_flow_study, self.path, cancel=self.owner.cancel,
                progress=partial(stage_progress, self.owner.events, self.owner.task_id + 1)), partial(self.show, self.path))

    def import_case(self):
        if not self.available(write=True):
            return
        name = self.name()
        if name:
            source = filedialog.askdirectory(parent=self, title='Sealed saved-mesh flow matching the selected budget')
            if source:
                self.owner.task(partial(service.import_wing_flow_study_case, self.path, name, source, cancel=self.owner.cancel), partial(self.show, self.path))

    def retry(self):
        if self.available(write=True):
            name = self.name()
            if name:
                self.owner.task(partial(service.retry_wing_flow_study_case, self.path, name), partial(self.show, self.path))

    def cancel_pending(self):
        if self.available(write=True):
            self.owner.task(partial(service.cancel_wing_flow_study_pending, self.path), partial(self.show, self.path))

    def recover(self):
        if self.available(write=True):
            self.owner.task(partial(service.recover_wing_flow_study, self.path), partial(self.show, self.path))

    def export(self):
        if self.available(write=True):
            output = self.owner.output('Portable flow study with history and comparison CSV')
            if output:
                self.owner.task(partial(service.export_wing_flow_study, self.path, output, cancel=self.owner.cancel))

    def plot(self):
        if self.available() and self.path:
            self.owner.task(partial(study_histories, self.path), self._plot)

    def _plot(self, histories):
        if self.owner is not None and not self.owner.closed:
            WingFlowPane._plot(self, histories)

    def readiness(self):
        if not self.available() or not self.path:
            return
        name = self.name()
        if name:
            root = self.path
            def review():
                path, _ = selected_flow(root, name)
                return str(path), review_wing_readiness(path)
            self.owner.task(review, self._readiness)

    def _readiness(self, result):
        if self.owner is not None and not self.owner.closed:
            path, report = result
            show_readiness(self, path, report)

    def compare(self):
        if self.available() and self.path:
            self.owner.task(partial(service.inspect_wing_flow_study, self.path), self._comparisons)

    def _comparisons(self, report):
        if self.owner is None or self.owner.closed:
            return
        window = tk.Toplevel(self)
        window.title('WHISPER | Current flow-budget comparisons')
        window.geometry('980x480')
        ttk.Label(window, text='Adjacent planned budgets only. Missing cases and queued retries are not bridged.', wraplength=940).pack(anchor='w', padx=8, pady=6)
        table = ttk.Treeview(window, columns=('pair','coefficient','change','limit','screen','gates'), show='headings')
        for name, width in (('pair',140), ('coefficient',90), ('change',120), ('limit',120), ('screen',100), ('gates',370)):
            table.heading(name, text=name.capitalize())
            table.column(name, width=width, minwidth=60)
        for pair in report['comparisons']:
            failed = ', '.join(k for k,v in pair['gates'].items() if not v) or 'none'
            label = f"{pair['baseline_iterations']} -> {pair['longer_iterations']}"
            for row in pair['coefficients']:
                table.insert('', 'end', values=(label, row['coefficient'].upper(), f"{row['signed_change']:.8g}",
                    f"{row['effective_limit']:.8g}", 'within limit' if row['within_limit'] else 'exceeds limit', failed))
            if not pair['coefficients']:
                table.insert('', 'end', values=(label, '', '', '', 'unavailable', failed))
        scroll = ttk.Scrollbar(window, orient='horizontal', command=table.xview)
        table.configure(xscrollcommand=scroll.set)
        scroll.pack(side='bottom', fill='x')
        ttk.Label(window, text=f"Study iteration sensitivity: {report['iteration_sensitivity']}. Numerical qualification blocked; physical validation not assessed.", wraplength=940).pack(side='bottom', fill='x', padx=8, pady=6)
        table.pack(fill='both', expand=True, padx=8)

    def selected(self, event=None):
        if self.report is None or not self.table.selection():
            return
        row = next(r for r in self.report['cases'] if r['name'] == self.table.selection()[0])
        history = '; '.join(f"{a['number']}: {a['status']} ({a['origin']})" for a in row['history']) or 'none'
        self.summary.set(f"{row['name']}: {row['status']}; execution {row.get('execution', 'not_acquired')}\nAttempts: {history}\n"
                         + (row.get('error') or 'All historical attempts are retained. Only current captures contribute to comparisons.')
                         + '\nGrid/domain sensitivity and physical validation remain unassessed.')

    def destroyed(self, event):
        if event.widget is self:
            for name in ('source', 'budgets', 'timeout', 'diagnostic', 'summary'):
                setattr(self, name, None)
            self.owner = self.table = self.buttons = None
