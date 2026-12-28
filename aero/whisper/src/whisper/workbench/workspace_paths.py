"""Shared file inputs belong to a single open WHISPER workspace."""
import tkinter as tk


def path_field(host, role, parent, default=""):
    """Bind by input meaning, never by extension, spelling or the last dialog.

    Detached panes used outside CfdUI retain private inputs. A workspace owns
    its variables across dimension changes, including short-lived dialogs.
    """
    fields = getattr(host, "_file_paths", None)
    if fields is None:
        return tk.StringVar(master=parent, value=default)
    if role not in fields:
        fields[role] = tk.StringVar(master=host.container, value=default)
    return fields[role]


def link_study_folders(host):
    """Keep the common parent in sync, preserving distinct legacy session paths."""
    left, right = host.study_frame.output, host.mesh_study_frame.output
    previous = [left.get(), right.get()]

    def sync(index, source, other):
        old, value = previous[index], source.get()
        previous[index] = value
        if getattr(host, "_restoring_studies", False):
            return
        if other.get() in ("", old) and other.get() != value:
            previous[1 - index] = value
            other.set(value)

    for index, (source, other) in enumerate(((left, right), (right, left))):
        token = source.trace_add("write", lambda *_, i=index, s=source, o=other: sync(i, s, o))
        frame = (host.study_frame, host.mesh_study_frame)[index]
        def detach(event, target=frame, variable=source, trace=token):
            if event.widget is target:
                variable.trace_remove("write", trace)
        frame.bind("<Destroy>", detach, add="+")


def restore_case_paths(host, values):
    """Rebind session inputs even if the 3D pages are not currently mounted."""
    for key in ("mesh", "output"):
        field = path_field(host, "case_" + key, host.container)
        field.set(values.get(key, ""))
        if values:
            host._run3d_variables[key] = field


def offer_wing_mesh(owner, path):
    """Only an opened mesh-only campaign or a successful mesh export qualifies."""
    fields = getattr(getattr(owner, "host", None), "_file_paths", {})
    target = fields.get("m6_mesh")
    if target is not None and not target.get().strip():
        target.set(str(path))
