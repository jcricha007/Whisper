"""Explicit launch configuration; Windows runs the stock engine inside WSL."""
from typing import Literal
from pydantic import Field, model_validator
from whisper.models import StrictModel

class FoamRuntime(StrictModel):
    mode: Literal['native','wsl'] = 'native'
    root: str = Field(min_length=1)
    version: Literal['2606','2612'] = '2612'  # 2606 is read-only for historical records
    distribution: str = Field(default='Ubuntu',pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$')
    @model_validator(mode='after')
    def absolute(self):
        if not self.root.startswith('/') or any(c.isspace() for c in self.root) or '\x00' in self.root:
            raise ValueError('Use an absolute Linux OpenCFD installation path without whitespace.')
        return self

class SlipstreamConfig(StrictModel):
    schema_version: Literal['1.0']='1.0'
    runtime: FoamRuntime
    workspace: str = Field(min_length=1)
    # Linux Python in an environment containing whisper-cfd[slipstream].
    python: str = '/usr/bin/python3'
    port: int = Field(default=8765,ge=1024,le=65535)
    cores: int = Field(default=6,ge=1,le=64)
    run_timeout_seconds: float = Field(default=14400,gt=0,le=604800)
    @model_validator(mode='after')
    def linux_paths(self):
        for name in ('workspace','python'):
            value=getattr(self,name)
            if not value.startswith('/') or any(c.isspace() for c in value) or '\x00' in value:
                raise ValueError(name+' must be an absolute Linux path without whitespace.')
        return self
