"""Owned temporary mesh attempts and explicit, atomic SU2 saves."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import threading


def mesh_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class MeshDraftStore:
    """Keep the last successful draft and at most one current/failed attempt."""
    def __init__(self, dimension="2d"):
        self._lease_lock=threading.RLock()
        self._leases=0
        self._close_pending=False
        self.dimension = dimension
        self.work = self.owner = None
        self.path = self.settings = self.result = None
        self.sha256 = None
        self.saved_path = self.last_save_path = None
        self.name = "mesh.su2"

    def begin(self) -> Path:
        with self._lease_lock:
            if self._leases:raise ValueError('Wait for owned mesh cleanup before starting another draft.')
        self._close_pending=False
        if self.work is not None and self.work is not self.owner:
            self.work.cleanup()
        self.work = tempfile.TemporaryDirectory(prefix=f"whisper-mesh-{self.dimension}-")
        return Path(self.work.name)

    def promote(self, path: Path, settings, name: str, *, result=None):
        signature = result["mesh_sha256"] if result is not None else mesh_digest(path)
        if self.owner is not None and self.owner is not self.work:
            self.owner.cleanup()
        self.owner = self.work
        self.path, self.settings, self.name = path.resolve(), settings, name
        self.sha256, self.result = signature, result
        self.saved_path = None

    def save(self, destination: Path) -> Path:
        if self.path is None:
            raise ValueError("Generate a successful mesh before saving it.")
        destination = destination.expanduser().resolve()
        if destination.suffix.lower() != ".su2":
            raise ValueError("Save the mesh with a .su2 extension.")
        for owner in (self.work, self.owner):
            if owner is not None and destination.is_relative_to(Path(owner.name).resolve()):
                raise ValueError("Choose a permanent folder outside the temporary mesh workspace.")
        temporary = None
        try:
            signature = hashlib.sha256()
            with self.path.open("rb") as source, tempfile.NamedTemporaryFile(
                    dir=destination.parent, suffix=".tmp", delete=False) as target:
                temporary = Path(target.name)
                while block := source.read(1024 * 1024):
                    signature.update(block)
                    target.write(block)
            if signature.hexdigest() != self.sha256:
                raise ValueError("The generated mesh changed; generate it again before saving.")
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.saved_path = self.last_save_path = destination
        return destination

    def saved(self) -> Path:
        if self.saved_path is None:
            raise ValueError("Save this mesh before loading it into Run.")
        if not self.saved_path.is_file() or mesh_digest(self.saved_path) != self.sha256:
            raise ValueError("The saved mesh is missing or changed. Save it again before loading into Run.")
        return self.saved_path

    def lease(self):
        """Retain only path/settings storage until an exact owned worker releases it."""
        with self._lease_lock:
            if self.work is None or self._close_pending:raise ValueError('No active mesh workspace to retain.')
            self._leases+=1
        released=False
        def release():
            nonlocal released
            with self._lease_lock:
                if released:return
                released=True;self._leases-=1
                if self._leases==0 and self._close_pending:self._close_now()
        return release

    def close(self):
        with self._lease_lock:
            if self._leases:
                self._close_pending=True
                return
            self._close_now()

    def _close_now(self):
        # Only delete TemporaryDirectory objects created here, never user files.
        for owner in {self.owner, self.work} - {None}:
            owner.cleanup()
        self.work = self.owner = None
        self.path = self.settings = self.result = self.sha256 = self.saved_path = None
        self.last_save_path = None


def mesh_drafts(host, dimension) -> MeshDraftStore:
    if not hasattr(host, "_mesh_drafts"):
        host._mesh_drafts = {}
        def cleanup(event):
            if event.widget is host.container:
                for store in host._mesh_drafts.values():
                    store.close()
        host.container.bind("<Destroy>", cleanup, add="+")
    return host._mesh_drafts.setdefault(dimension, MeshDraftStore(dimension))
