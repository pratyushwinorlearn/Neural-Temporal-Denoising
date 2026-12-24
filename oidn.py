"""Minimal binding to the Intel OIDN CPU library shipped with Blender."""

import ctypes as c
import os
from pathlib import Path
from time import perf_counter

import numpy as np


class OIDN:
    def __init__(self, blender):
        shared = Path(blender).resolve().parent / 'blender.shared'
        self.directory = os.add_dll_directory(str(shared))
        self.lib = c.CDLL(str(shared / 'OpenImageDenoise.dll'))
        ptr, name, size = c.c_void_p, c.c_char_p, c.c_size_t
        for function, result, parameters in (
            ('NewDevice', ptr, [c.c_int]),
            ('SetDeviceInt', None, [ptr, name, c.c_int]),
            ('CommitDevice', None, [ptr]),
            ('GetDeviceInt', c.c_int, [ptr, name]),
            ('GetDeviceError', c.c_int, [ptr, c.POINTER(name)]),
            ('NewFilter', ptr, [ptr, name]),
            ('SetSharedFilterImage', None, [ptr, name, ptr, c.c_int, size, size, size, size, size]),
            ('SetFilterBool', None, [ptr, name, c.c_bool]),
            ('CommitFilter', None, [ptr]),
            ('ExecuteFilter', None, [ptr]),
            ('ReleaseFilter', None, [ptr]),
            ('ReleaseDevice', None, [ptr]),
        ):
            fn = getattr(self.lib, 'oidn' + function)
            fn.restype, fn.argtypes = result, parameters
        self.device = self.lib.oidnNewDevice(1)  # OIDN_DEVICE_TYPE_CPU
        self.check()
        self.lib.oidnSetDeviceInt(self.device, b'numThreads', 4)
        self.lib.oidnCommitDevice(self.device)
        self.check()
        self.version = '.'.join(str(self.lib.oidnGetDeviceInt(self.device, key)) for key in
                                (b'versionMajor', b'versionMinor', b'versionPatch'))

    def check(self):
        message = c.c_char_p()
        if self.lib.oidnGetDeviceError(self.device, c.byref(message)):
            raise RuntimeError(f'OIDN: {message.value}')

    def denoise(self, rgb, albedo, normal):
        start = perf_counter()
        output = np.empty_like(rgb, order='C')
        images = [(key, np.ascontiguousarray(value, dtype=np.float32)) for key, value in
                  ((b'color', rgb), (b'albedo', albedo), (b'normal', normal), (b'output', output))]
        filter_id = self.lib.oidnNewFilter(self.device, b'RT')
        self.check()
        try:
            height, width = rgb.shape[:2]
            for key, value in images:
                self.lib.oidnSetSharedFilterImage(
                    filter_id, key, value.ctypes.data, 3, width, height, 0, 0, 0,  # OIDN_FORMAT_FLOAT3
                )
            self.lib.oidnSetFilterBool(filter_id, b'hdr', True)
            self.lib.oidnSetFilterBool(filter_id, b'cleanAux', False)
            self.lib.oidnCommitFilter(filter_id)
            self.check()
            self.lib.oidnExecuteFilter(filter_id)
            self.check()
        finally:
            self.lib.oidnReleaseFilter(filter_id)
        if not np.isfinite(output).all():
            raise ValueError('Non-finite OIDN output')
        return output, perf_counter() - start

    def close(self):
        self.lib.oidnReleaseDevice(self.device)
        self.directory.close()
