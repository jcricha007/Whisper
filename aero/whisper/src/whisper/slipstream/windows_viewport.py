"""Native Windows child-window attachment, independent of Chromium."""
import ctypes
from ctypes import wintypes as w


class NativeViewport:
    def __init__(self, parent, child):
        self.parent, self.child = parent, child
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        declarations = {
            'IsWindow': ([w.HWND], w.BOOL),
            'GetParent': ([w.HWND], w.HWND),
            'SetParent': ([w.HWND, w.HWND], w.HWND),
            'GetWindowLongPtrW': ([w.HWND, ctypes.c_int], ctypes.c_ssize_t),
            'SetWindowLongPtrW': ([w.HWND, ctypes.c_int, ctypes.c_ssize_t], ctypes.c_ssize_t),
            'SetWindowPos': ([w.HWND, w.HWND, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, w.UINT], w.BOOL),
        }
        for name, (args, result) in declarations.items():
            method = getattr(self.user, name)
            method.argtypes, method.restype = args, result

    def attach(self):
        if not self.user.IsWindow(self.parent) or not self.user.IsWindow(self.child):
            raise RuntimeError('The embedded viewport was closed.')
        style = self.user.GetWindowLongPtrW(self.child, -16)
        # CHILD | CLIPSIBLINGS, remove POPUP. Keep all other Qt window styles.
        style = (style & ~0x80000000) | 0x40000000 | 0x04000000
        ctypes.set_last_error(0)
        previous = self.user.SetWindowLongPtrW(self.child, -16, style)
        if not previous and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        ctypes.set_last_error(0)
        previous = self.user.SetParent(self.child, self.parent)
        if not previous and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        if self.user.GetParent(self.child) != self.parent:
            raise RuntimeError('The viewer did not attach to its viewport.')

    def describe(self):
        return dict(child=self.child, parent=self.user.GetParent(self.child),
                    expected_parent=self.parent,
                    style=self.user.GetWindowLongPtrW(self.child, -16) & 0xffffffff)

    def is_attached(self):
        if not self.user.IsWindow(self.child):
            return False
        state = self.describe()
        return (state['parent'] == self.parent and bool(state['style'] & 0x40000000)
                and not state['style'] & 0x80000000)

    def resize(self, width, height):
        # FRAMECHANGED | NOZORDER | NOACTIVATE. Coordinates are parent pixels.
        if not self.user.SetWindowPos(self.child, None, 0, 0,
                                      max(1, width), max(1, height), 0x34):
            raise ctypes.WinError(ctypes.get_last_error())
