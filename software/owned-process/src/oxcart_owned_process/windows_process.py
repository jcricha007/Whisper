"""Minimal suspended Windows process with retained original thread/pipe handles.

Only trusted caller code supplies the command/environment. No shell, PID-name lookup,
thread rediscovery, inherited arbitrary handles, or breakaway flags.
"""
import ctypes
import os
import subprocess


class OwnedProcessStartError(OSError):
    """Creation failed but an exact owned process/handles still require cleanup."""
    def __init__(self, message, process):
        super().__init__(message)
        self.process = process


class SuspendedProcess:
    def __init__(self, arguments, *, cwd, environment, job_handle):
        if os.name != 'nt': raise OSError('Suspended owned process requires Windows')
        if type(job_handle) is not int or job_handle <= 0:
            raise ValueError('A live owned Job handle is required at process creation')
        from ctypes import wintypes as w
        import msvcrt
        class Security(ctypes.Structure):
            _fields_ = [('length', w.DWORD), ('descriptor', ctypes.c_void_p), ('inherit', w.BOOL)]
        class Startup(ctypes.Structure):
            _fields_ = [('cb', w.DWORD), ('reserved', w.LPWSTR), ('desktop', w.LPWSTR), ('title', w.LPWSTR),
                ('x', w.DWORD), ('y', w.DWORD), ('xsize', w.DWORD), ('ysize', w.DWORD),
                ('charsx', w.DWORD), ('charsy', w.DWORD), ('fill', w.DWORD), ('flags', w.DWORD),
                ('show', w.WORD), ('reservedsize', w.WORD), ('reservedptr', ctypes.c_void_p),
                ('stdin', w.HANDLE), ('stdout', w.HANDLE), ('stderr', w.HANDLE)]
        class ExtendedStartup(ctypes.Structure):
            _fields_ = [('startup', Startup), ('attributes', ctypes.c_void_p)]
        class ProcessInfo(ctypes.Structure):
            _fields_ = [('process', w.HANDLE), ('thread', w.HANDLE), ('pid', w.DWORD), ('tid', w.DWORD)]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        declarations = {
            'CreatePipe': ([ctypes.POINTER(w.HANDLE), ctypes.POINTER(w.HANDLE), ctypes.POINTER(Security), w.DWORD], w.BOOL),
            'SetHandleInformation': ([w.HANDLE, w.DWORD, w.DWORD], w.BOOL),
            'CloseHandle': ([w.HANDLE], w.BOOL),
            'InitializeProcThreadAttributeList': ([ctypes.c_void_p, w.DWORD, w.DWORD, ctypes.POINTER(ctypes.c_size_t)], w.BOOL),
            'UpdateProcThreadAttribute': ([ctypes.c_void_p, w.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p], w.BOOL),
            'DeleteProcThreadAttributeList': ([ctypes.c_void_p], None),
            'CreateProcessW': ([w.LPCWSTR, w.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, w.BOOL, w.DWORD, ctypes.c_void_p, w.LPCWSTR, ctypes.POINTER(ExtendedStartup), ctypes.POINTER(ProcessInfo)], w.BOOL),
            'ResumeThread': ([w.HANDLE], w.DWORD),
            'WaitForSingleObject': ([w.HANDLE, w.DWORD], w.DWORD),
            'GetExitCodeProcess': ([w.HANDLE, ctypes.POINTER(w.DWORD)], w.BOOL),
            'TerminateProcess': ([w.HANDLE, w.UINT], w.BOOL),
        }
        for name, (args, result) in declarations.items():
            function = getattr(kernel, name); function.argtypes = args; function.restype = result
        self._kernel = kernel; self._handle = self._thread_handle = None
        self.stdin = self.stdout = self.stderr = None; self.returncode = None
        self.pid = None; self._resumed = False
        handles = set(); attributes = None; initialized = False
        try:
            security = Security(ctypes.sizeof(Security), None, True)
            def pipe():
                read, write = w.HANDLE(), w.HANDLE()
                self._ok(kernel.CreatePipe(ctypes.byref(read), ctypes.byref(write), ctypes.byref(security), 0))
                handles.update((read.value, write.value)); return read.value, write.value
            child_in, parent_in = pipe(); parent_out, child_out = pipe(); parent_err, child_err = pipe()
            for handle in (parent_in, parent_out, parent_err): self._ok(kernel.SetHandleInformation(handle, 1, 0))
            size = ctypes.c_size_t()
            kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
            if not size.value: raise ctypes.WinError(ctypes.get_last_error())
            attributes = ctypes.create_string_buffer(size.value)
            self._ok(kernel.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)))
            initialized = True
            inherited = (w.HANDLE * 3)(child_in, child_out, child_err)
            self._ok(kernel.UpdateProcThreadAttribute(attributes, 0, 0x00020002,
                ctypes.cast(inherited, ctypes.c_void_p), ctypes.sizeof(inherited), None, None))
            # PROC_THREAD_ATTRIBUTE_JOB_LIST: assignment is part of creation,
            # including host death before stream setup or constructor return.
            jobs = (w.HANDLE * 1)(job_handle)
            self._ok(kernel.UpdateProcThreadAttribute(attributes, 0, 0x0002000D,
                ctypes.cast(jobs, ctypes.c_void_p), ctypes.sizeof(jobs), None, None))
            startup = ExtendedStartup(); startup.startup.cb = ctypes.sizeof(startup)
            startup.startup.flags = 0x100  # STARTF_USESTDHANDLES
            startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = child_in, child_out, child_err
            startup.attributes = ctypes.cast(attributes, ctypes.c_void_p)
            process = ProcessInfo()
            command = ctypes.create_unicode_buffer(subprocess.list2cmdline([os.fspath(x) for x in arguments]))
            block = ctypes.create_unicode_buffer('\0'.join(key + '=' + value for key, value in sorted(environment.items())) + '\0\0')
            flags = 0x4 | 0x400 | 0x80000 | 0x08000000  # SUSPENDED, UNICODE_ENV, EXTENDED_STARTUP, NO_WINDOW
            self._ok(kernel.CreateProcessW(os.fspath(arguments[0]), command, None, None, True,
                flags, block, os.fspath(cwd), ctypes.byref(startup), ctypes.byref(process)))
            self._handle, self._thread_handle, self.pid = process.process, process.thread, process.pid
            for handle in (child_in, child_out, child_err): self._ok(kernel.CloseHandle(handle)); handles.remove(handle)
            def stream(handle, mode, flags):
                fd = msvcrt.open_osfhandle(handle, flags | os.O_BINARY)
                handles.remove(handle)  # fd now owns the Windows handle.
                return os.fdopen(fd, mode, buffering=0)
            self.stdin = stream(parent_in, 'wb', os.O_WRONLY)
            self.stdout = stream(parent_out, 'rb', os.O_RDONLY)
            self.stderr = stream(parent_err, 'rb', os.O_RDONLY)
        except BaseException as exc:
            if self._handle:
                try:
                    self.kill()
                    self.wait(timeout=5)
                    self.close()
                except (OSError, TimeoutError) as cleanup:
                    # Transfer the original handles, never abandon or claim exit.
                    raise OwnedProcessStartError('Startup failed; owned cleanup remains unconfirmed: ' + str(cleanup), self) from exc
            else:
                self.close()
            raise
        finally:
            if initialized: kernel.DeleteProcThreadAttributeList(attributes)
            for handle in handles: kernel.CloseHandle(handle)

    @staticmethod
    def _ok(result):
        if not result: raise ctypes.WinError(ctypes.get_last_error())

    def resume(self):
        if self._resumed or not self._thread_handle or self.poll() is not None:
            raise OSError('owned primary thread cannot be resumed in this state')
        previous = self._kernel.ResumeThread(self._thread_handle)
        if previous != 1:
            raise OSError('owned primary thread did not have exactly one suspend count')
        self._resumed = True
        self._ok(self._kernel.CloseHandle(self._thread_handle)); self._thread_handle = None

    def poll(self):
        if self.returncode is not None: return self.returncode
        if not self._handle: return None
        state = self._kernel.WaitForSingleObject(self._handle, 0)
        if state == 258: return None
        if state != 0: raise ctypes.WinError(ctypes.get_last_error())
        from ctypes import wintypes as w
        code = w.DWORD(); self._ok(self._kernel.GetExitCodeProcess(self._handle, ctypes.byref(code)))
        self.returncode = code.value
        return self.returncode

    def wait(self, timeout=10):
        if type(timeout) not in (int, float) or not 0 <= timeout <= 10:
            raise ValueError('owned process waits must be bounded to at most ten seconds')
        state = self._kernel.WaitForSingleObject(self._handle, int(timeout*1000))
        if state == 258: raise TimeoutError('owned process exit is not confirmed')
        if state != 0: raise ctypes.WinError(ctypes.get_last_error())
        return self.poll()

    def kill(self):
        if self.poll() is None: self._ok(self._kernel.TerminateProcess(self._handle, 73))

    def close(self):
        for stream in (self.stdin, self.stdout, self.stderr):
            if stream is not None and not stream.closed: stream.close()
        for name in ('_thread_handle', '_handle'):
            handle = getattr(self, name)
            if handle:
                self._ok(self._kernel.CloseHandle(handle)); setattr(self, name, None)
