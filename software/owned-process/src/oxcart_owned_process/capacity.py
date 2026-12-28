"""High-capacity process ceilings; allocation remains demand-driven."""
import ctypes
import os

MAX_SECONDS = 7 * 24 * 60 * 60
MAX_THREADS = 256
MAX_FILE_BYTES = 16 * 1024**3
MAX_TOTAL_BYTES = 128 * 1024**3
MAX_MEMORY_BYTES = 1024**4


def memory_budget():
    """Limit owned process commit to 80% of installed physical RAM.

    This is a Job commit limit, not an allocation or available-memory guarantee.
    Non-Windows/read-failure fallback retains the previous 4 GiB allowance.
    """
    if os.name == 'nt':
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in ('total', 'available', 'page_total',
                'page_available', 'virtual_total', 'virtual_available', 'extended')]
        status = Status(); status.length = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) and status.total:
                return min(MAX_MEMORY_BYTES, max(1, status.total * 4 // 5))
        except (OSError, AttributeError):
            pass
    return 4 * 1024**3
