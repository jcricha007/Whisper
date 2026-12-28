"""Shared creation-time Job policy; HELIX defaults to two processes."""
import ctypes
import mmap
import os
import threading

class WindowsJob:
    def __init__(self, limits, *, active_process_limit=2):
        if type(active_process_limit) is not int or active_process_limit not in (1, 2):
            raise ValueError('Owned Job process limit must be one or two')
        if os.name != 'nt': raise OSError('Owned Job execution requires Windows')
        # Windows stores commit limits in whole pages. Round down so the
        # enforced ceiling never exceeds the caller's byte budget, then retain
        # exact readback verification of the effective limits below.
        memory_bytes = limits.memory_bytes // mmap.PAGESIZE * mmap.PAGESIZE
        if memory_bytes == 0:
            raise ValueError('Owned Job memory budget must be at least one system page')
        from ctypes import wintypes as w
        class Basic(ctypes.Structure):
            _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64),
                ('flags', w.DWORD), ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t),
                ('processes', w.DWORD), ('affinity', ctypes.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                ('job_memory', ctypes.c_size_t), ('peak_process_memory', ctypes.c_size_t), ('peak_job_memory', ctypes.c_size_t)]
        self._extended = Extended
        self._kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self._kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        self._kernel.CreateJobObjectW.restype = w.HANDLE
        for name, args in (
            ('SetInformationJobObject', [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]),
            ('QueryInformationJobObject', [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]),
            ('IsProcessInJob', [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]),
            ('TerminateJobObject', [w.HANDLE, w.UINT]), ('CloseHandle', [w.HANDLE]),
            ('SetHandleInformation', [w.HANDLE, w.DWORD, w.DWORD]),
            ('GetProcessId', [w.HANDLE])):
            function = getattr(self._kernel, name); function.argtypes = args; function.restype = w.BOOL
        self._kernel.GetProcessId.restype = w.DWORD
        self._kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        self._kernel.OpenProcess.restype = w.HANDLE
        self.handle = self._kernel.CreateJobObjectW(None, None)
        if not self.handle: raise ctypes.WinError(ctypes.get_last_error())
        self._lock = threading.Lock()
        try:
            self._ok(self._kernel.SetHandleInformation(self.handle, 1, 0))
            expected = Extended()
            # JOB_TIME | ACTIVE_PROCESS | PROCESS_MEMORY | JOB_MEMORY | KILL_ON_CLOSE
            expected.basic.flags = 0x4 | 0x8 | 0x100 | 0x200 | 0x2000
            expected.basic.job_time = limits.cpu_seconds * 10_000_000
            expected.basic.processes = active_process_limit  # HELIX default: launcher plus interpreter.
            expected.process_memory = expected.job_memory = memory_bytes
            self._ok(self._kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(expected), ctypes.sizeof(expected)))
            actual = Extended()
            self._ok(self._kernel.QueryInformationJobObject(self.handle, 9, ctypes.byref(actual), ctypes.sizeof(actual), None))
            if (actual.basic.flags & expected.basic.flags != expected.basic.flags
                    or actual.basic.flags & (0x800 | 0x1000)
                    or actual.basic.job_time != expected.basic.job_time or actual.basic.processes != active_process_limit
                    or actual.process_memory != memory_bytes or actual.job_memory != memory_bytes):
                raise OSError('owned Job limits did not round-trip exactly')
        except BaseException:
            self.close(); raise

    @staticmethod
    def _ok(result):
        if not result: raise ctypes.WinError(ctypes.get_last_error())

    def verify_launcher(self, process):
        from ctypes import wintypes as w
        with self._lock:
            member = w.BOOL()
            self._ok(self._kernel.IsProcessInJob(int(process._handle), self.handle, ctypes.byref(member)))
            if not member.value: raise OSError('owned worker Job membership was not verified')

    def verify_worker_pid(self, pid):
        from ctypes import wintypes as w
        if type(pid) is not int or not 0 < pid <= 0xffffffff:
            raise ValueError('invalid contained interpreter identity')
        handle = self._kernel.OpenProcess(0x1000 | 0x100000, False, pid)
        if not handle: raise ctypes.WinError(ctypes.get_last_error())
        try:
            with self._lock:
                member = w.BOOL()
                self._ok(self._kernel.IsProcessInJob(handle, self.handle, ctypes.byref(member)))
                if not member.value or self._kernel.GetProcessId(handle) != pid:
                    raise OSError('actual interpreter is not a verified owned Job member')
        finally: self._ok(self._kernel.CloseHandle(handle))

    def active_processes(self):
        from ctypes import wintypes as w
        class Accounting(ctypes.Structure):
            _fields_ = [('user', ctypes.c_int64), ('kernel', ctypes.c_int64),
                ('period_user', ctypes.c_int64), ('period_kernel', ctypes.c_int64),
                ('page_faults', w.DWORD), ('total', w.DWORD), ('active', w.DWORD), ('terminated', w.DWORD)]
        with self._lock:
            if not self.handle: return 0
            value = Accounting()
            self._ok(self._kernel.QueryInformationJobObject(self.handle, 1, ctypes.byref(value), ctypes.sizeof(value), None))
            return value.active

    def terminate(self):
        with self._lock:
            if self.handle: self._ok(self._kernel.TerminateJobObject(self.handle, 73))

    def close(self):
        with self._lock:
            if self.handle:
                self._ok(self._kernel.CloseHandle(self.handle))
                self.handle = None

