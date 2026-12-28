"""Editable starting points; no geometry work, solver launch or accuracy claim."""
from dataclasses import asdict
import os
from ..capacity import MAX_NODES, MAX_CELLS, MAX_SECONDS, MAX_THREADS

NAMES = ('Quick rough', 'Medium', 'High fidelity (long run)')
MAXIMUM_NAME = 'Maximum capacity (expert)'


def presets(dimension):
    if dimension == 3:
        names = (*NAMES, MAXIMUM_NAME)
        from .cfd_mesh3d import Mesh3dSettings
        base = asdict(Mesh3dSettings())
        levels = (
            dict(body_size_mm=60., minimum_size_mm=1., farfield_size_mm=1200.,
                 narrow_feature_size_mm=1., curvature_points=24, distance_sampling=10, max_nodes=100000,
                 max_cells=200000, max_seconds=600.),
            dict(body_size_mm=30., minimum_size_mm=.1, farfield_size_mm=600.,
                 curvature_points=60, distance_sampling=20, max_nodes=250000,
                 max_cells=500000, max_seconds=1800.),
            dict(body_size_mm=10., minimum_size_mm=.1, farfield_size_mm=300.,
                 curvature_points=120, distance_sampling=40, max_nodes=MAX_NODES,
                 max_cells=MAX_CELLS, max_seconds=float(MAX_SECONDS)),
            dict(body_size_mm=5., minimum_size_mm=.05, farfield_size_mm=150.,
                 curvature_points=180, distance_sampling=80, max_nodes=MAX_NODES,
                 max_cells=MAX_CELLS, max_seconds=float(MAX_SECONDS), algorithm_3d=10,
                 threads=min(os.cpu_count() or 1, MAX_THREADS)),
        )
    elif dimension == 2:
        names = NAMES
        from .cfd_mesh import MeshSettings
        base = asdict(MeshSettings())
        levels = (
            dict(airfoil_size_fraction=.01, farfield_size_fraction=4.,
                 curvature_points=20, distance_sampling=80),
            dict(airfoil_size_fraction=.004, farfield_size_fraction=2.,
                 curvature_points=40, distance_sampling=160),
            dict(airfoil_size_fraction=.001, farfield_size_fraction=1.,
                 curvature_points=80, distance_sampling=400),
        )
    else:
        raise ValueError('Mesh presets require 2D or 3D')
    # Boundary names belong to the receiving case and must remain unchanged.
    base = {key: value for key, value in base.items() if not key.endswith('_marker')}
    return {name: dict(base, **level) for name, level in zip(names, levels)}


def matching_preset(values, dimension):
    for name, expected in presets(dimension).items():
        try:
            if all((str(values[key]).lower() in {'1', 'true'} if isinstance(value, bool)
                    else type(value)(values[key])) == value for key, value in expected.items()):
                return name
        except (ValueError, TypeError, KeyError, OverflowError):
            pass
    return 'Custom'


def build_preset_bar(parent, variables, *, dimension, busy, compact=False):
    import tkinter as tk
    from tkinter import ttk, messagebox
    frame = ttk.Frame(parent, padding=(0, 4))
    selected = tk.StringVar(master=frame)
    ttk.Label(frame, text='Mesh preset').pack(side='left', padx=(0, 8))
    choice = ttk.Combobox(frame, textvariable=selected, values=(*presets(dimension), 'Custom'),
                          state='readonly', width=25)
    choice.pack(side='left')
    note = ('3D sizes are in mm. Maximum capacity allows 50M nodes / 250M cells; spacing controls resolution. RAM and disk may limit the achievable mesh. '
            'Tetrahedral presets do not provide a wall-resolved RANS mesh.' if dimension == 3 else
            '2D sizes are fractions of chord. Review near-wall settings for your flow case.')
    details = 'Select, edit any value, then Generate mesh. ' + note
    if compact:
        ttk.Button(frame, text='?', width=3,
                   command=lambda: messagebox.showinfo('Mesh presets', details, parent=frame)).pack(side='left', padx=(5, 0))
    else:
        ttk.Label(frame, text=details, wraplength=750).pack(side='left', padx=10)
    updating = False

    def refresh(*_):
        if not updating:
            selected.set(matching_preset({key: var.get() for key, var in variables.items()}, dimension))

    def apply(_event=None):
        nonlocal updating
        name = selected.get()
        if name == 'Custom':
            refresh()
            return
        if busy():
            refresh()
            messagebox.showinfo('Mesh preset', 'Finish the active operation before changing presets.', parent=frame)
            return
        updating = True
        try:
            for key, value in presets(dimension)[name].items():
                variables[key].set(value if isinstance(value, bool) else str(value))
        finally:
            updating = False
            refresh()

    traces = [(var, var.trace_add('write', refresh)) for var in variables.values()]
    def destroy(event):
        if event.widget is frame:
            for var, token in traces:
                var.trace_remove('write', token)
    frame.bind('<Destroy>', destroy, add='+')
    choice.bind('<<ComboboxSelected>>', apply)
    frame.selection, frame.choice, frame.apply = selected, choice, apply
    refresh()
    return frame
