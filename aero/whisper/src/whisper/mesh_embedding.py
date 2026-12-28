"""Protocol-1 native STEP form embedding; no host imports or runtime probing."""
from dataclasses import dataclass
import re
from typing import Callable

EMBEDDING_PROTOCOL=1


@dataclass(frozen=True)
class SourceBinding:
    path:str
    sha256:str
    label:str
    producer:str
    units_frame_note:str
    warnings:tuple[str,...]=()

    def __post_init__(self):
        if not isinstance(self.sha256,str) or re.fullmatch('[0-9a-f]{64}',self.sha256) is None:
            raise ValueError('An exact accepted STEP digest is required.')
        if not all(isinstance(value,str) and len(value)<=4096 for value in (self.path,self.label,self.producer,self.units_frame_note)):
            raise ValueError('Bounded source association text is required.')
        if not isinstance(self.warnings,tuple) or len(self.warnings)>64 or any(not isinstance(v,str) or len(v)>4096 for v in self.warnings):
            raise ValueError('Bounded source warnings are required.')


@dataclass(frozen=True)
class MeshAttempt:
    directory:str
    job_id:str
    pre_launch_guard:Callable[[],None]
    retain_outcome:Callable[[dict],None]|None=None

    def __post_init__(self):
        if not isinstance(self.directory,str) or not isinstance(self.job_id,str) or not callable(self.pre_launch_guard):
            raise ValueError('A fixed evidence destination, job identity and trusted guard are required.')
        if self.retain_outcome is not None and not callable(self.retain_outcome):
            raise ValueError('Outcome retention must be a trusted non-Tk callback.')


class MeshController:
    """Owner-thread controller; only the attempt's non-Tk guard enters a worker."""
    def __init__(self,parent,*,reserve_attempt):
        from .workbench.cfd_mesh_drafts import MeshDraftStore
        from .workbench.cfd_mesh3d_ui import Mesh3dFrame
        self.reserve_attempt=reserve_attempt
        self.variables={};self.drafts=MeshDraftStore('3d')
        self.binding=None;self.attempt=None;self.closed=False;self._outcome=None
        self.frame=Mesh3dFrame(parent,embedding=self)
        import tkinter as tk
        from tkinter import ttk
        self.association=tk.StringVar(master=self.frame,value='No accepted source selected.')
        ttk.Label(self.frame,textvariable=self.association,wraplength=900).pack(fill='x',before=self.frame.winfo_children()[0])
        self.frame.message.set('Select an accepted project STEP reference. No runtime is probed on mount.')

    def bind_source(self,binding):
        if self.closed:raise RuntimeError('Native mesh panel is closed.')
        if self.running():raise RuntimeError('Cancel and wait for exact cleanup before changing source.')
        if not isinstance(binding,SourceBinding):raise ValueError('A pinned source binding is required.')
        self.binding=binding;self.frame.source.set(binding.path)
        self.association.set('\n'.join((binding.label,'Original producer: '+binding.producer,binding.units_frame_note,*binding.warnings)))
        self.frame.message.set('Review explicit mesh settings; measurement and meshing are separate actions.')

    def clear_source(self):
        """Revoke future starts without discarding an immutable live attempt."""
        if self.closed:return
        self.binding=None
        self.cancel()
        self.frame.source.set('')
        self.association.set('No accepted source selected. Previous attempt evidence remains retained.')
        self.frame.message.set('Source selection changed. Select a fresh accepted STEP reference before starting.')

    def record(self,outcome,error):
        self._outcome=dict(attempt=self.attempt,outcome=outcome,error=error)

    def _collect_finished(self):
        task=self.frame.process
        if task is not None and task.done.is_set():
            if self.frame.timer is not None:
                try:self.frame.after_cancel(self.frame.timer)
                except Exception:pass
                self.frame.timer=None
            # Follow the normal native completion delivery, including its
            # visible retained-result status. Recover only if delivery failed.
            self.frame._poll_owned_step()
            if self.frame.process is task:
                task.thread.join();self.record(task.result,task.error)
                self.frame._release_task(task)

    def running(self):
        self._collect_finished()
        return self.frame.process is not None

    def take_outcome(self):
        self._collect_finished();value=self._outcome;self._outcome=None;return value

    def cancel(self):
        task=self.frame.process
        if task is not None:task.cancel();self.frame.cancelled=True

    def request_close(self):
        self.cancel();return not self.running()

    def unmount(self):
        if self.running():raise RuntimeError('Owned STEP cleanup is still active; cannot unmount.')
        if self.closed:return
        self.closed=True
        if self.frame.timer is not None:
            self.frame.after_cancel(self.frame.timer);self.frame.timer=None
        self.drafts.close();self.frame.destroy()
        self.frame.embedding=None  # Break controller/view cycle on the Tk owner thread.


def mount(parent,*,reserve_attempt):
    return MeshController(parent,reserve_attempt=reserve_attempt)
