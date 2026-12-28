"""Stage-based mesh progress; native logs refine the estimate, never the clock."""
import json
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk


class MeshProgress:
    def __init__(self, dimension=3):
        self.dimension = dimension
        self.reset()

    def reset(self):
        self.value = 0.0
        self.stage_name = 'Preparing mesher'
        self.finished = False

    def advance(self, value, label):
        if not self.finished and value >= self.value:
            self.value = min(99.0, value)
            self.stage_name = label

    def stage(self, name):
        if not isinstance(name, str):
            return
        text = name.lower()
        stages = (
            (('loading gmsh', 'importing step'), 5),
            (('building airfoil', 'building external farfield'), 12),
            (('configuring mesh',), 18),
            (('meshing body', 'generating surface', 'generating cells'), 25),
            (('generating tetrahedral', 'generating volume', 'filling air core'), 60),
            (('optimizing',), 85),
            (('reading gmsh cell',), 90),
            (('writing',), 94),
            (('checking completed mesh', 'mesh generated;', 'mesh generation complete'), 98),
        )
        for phrases, value in stages:
            if any(phrase in text for phrase in phrases):
                self.advance(value, name)
                return

    def feed(self, text):
        # Logs may be repeated bounded diagnostic tails, or partial live lines.
        # Advancing only monotonically prevents older tail records from resetting progress.
        for line in text.splitlines():
            self.stage(line.removeprefix('WHISPER_STAGE: ').strip())
            lower = line.lower()
            if 'done meshing 1d' in lower:
                self.advance(25, 'Meshing surfaces')
            elif 'done meshing 2d' in lower:
                self.advance(60 if self.dimension == 3 else 90, 'Surface mesh generated')
            elif 'done meshing 3d' in lower:
                self.advance(85, 'Volume mesh generated')
            match = re.search(r'\[\s*(\d+(?:\.\d+)?)\s*%\s*\].*?Meshing\s+(curve|surface|volume)\b', line, re.I)
            if match:
                fraction = float(match[1]) / 100
                if not 0 <= fraction <= 1:
                    continue
                phase = match[2].lower()
                low, high = {'curve': (18, 25), 'surface': (25, 60 if self.dimension == 3 else 90),
                             'volume': (60, 85)}[phase]
                self.advance(low + (high - low) * fraction, f'Meshing {phase}s')

    def complete(self):
        self.finished = True
        self.value = 100.0
        self.stage_name = 'Complete'


class MeshProgressbar(ttk.Progressbar):
    """A green fill on Windows as well as themes that honor custom colours."""
    @staticmethod
    def configure_style(master):
        style = ttk.Style(master)
        name = 'WhisperMesh.Horizontal.TProgressbar'
        # Vista's native element ignores background colours. A dedicated clam
        # element leaves the rest of the application's selected theme intact.
        for part in ('trough', 'pbar'):
            element = 'WhisperMesh.' + part
            if element not in style.element_names():
                style.element_create(element, 'from', 'clam', 'Horizontal.Progressbar.' + part)
        style.layout(name, [('WhisperMesh.trough', {'sticky': 'nswe', 'children': [
            ('WhisperMesh.pbar', {'side': 'left', 'sticky': 'ns'})]})])
        style.configure(name, background='#28a745', troughcolor='#25302a', bordercolor='#25302a',
                        lightcolor='#28a745', darkcolor='#28a745', thickness=18)
        return name

    def __init__(self, master, *, dimension=3):
        name = self.configure_style(master)
        super().__init__(master, mode='determinate', maximum=100, style=name)
        self.bind('<<ThemeChanged>>', lambda _event: self.configure(style=self.configure_style(self)), add='+')
        self.progress = MeshProgress(dimension)
        self.caption = tk.StringVar(self)
        self.reset()

    def reset(self):
        self.progress.reset()
        self.event_offset = 0
        self.event_partial = ''
        self.render()

    def render(self):
        self.configure(value=self.progress.value)
        prefix = 'Completed' if self.progress.finished else 'Estimated progress'
        self.caption.set(f'{prefix}: {self.progress.value:.0f}% — {self.progress.stage_name}')

    def stage(self, name):
        self.progress.stage(name)
        self.render()

    def feed(self, text):
        self.progress.feed(text)
        self.render()

    def read_events(self, path):
        try:
            with Path(path).open(encoding='utf-8') as stream:
                stream.seek(self.event_offset)
                addition = stream.read(65536)
                self.event_offset = stream.tell()
        except (OSError, UnicodeError):
            return
        lines = (self.event_partial + addition).split('\n')
        self.event_partial = lines.pop()[-4096:]
        for line in lines:
            try:
                event = json.loads(line)
                self.stage(event.get('stage'))
            except (ValueError, AttributeError):
                pass

    def complete(self):
        self.progress.complete()
        self.render()
