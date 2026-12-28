"""Exercise real Windows Job limit readback without starting a process."""
import ctypes
import mmap
import os
from types import SimpleNamespace

import pytest

from oxcart_owned_process.windows_job import WindowsJob


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job API')
@pytest.mark.parametrize('extra', [0, 1, mmap.PAGESIZE - 1])
def test_commit_budget_is_rounded_down_and_verified(extra):
    requested = 64 * 1024**2 + extra
    job = WindowsJob(SimpleNamespace(memory_bytes=requested, cpu_seconds=120))
    try:
        actual = job._extended()
        job._ok(job._kernel.QueryInformationJobObject(
            job.handle, 9, ctypes.byref(actual), ctypes.sizeof(actual), None))
        assert actual.process_memory == actual.job_memory == 64 * 1024**2
        assert actual.process_memory <= requested
        assert actual.basic.processes == 2
        assert actual.basic.flags & 0x2000  # KILL_ON_JOB_CLOSE remains enforced.
        assert not actual.basic.flags & (0x800 | 0x1000)  # No breakaway.
    finally:
        job.close()


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job API')
def test_subpage_budget_cannot_become_unlimited():
    with pytest.raises(ValueError, match='one system page'):
        WindowsJob(SimpleNamespace(memory_bytes=mmap.PAGESIZE - 1, cpu_seconds=120))
