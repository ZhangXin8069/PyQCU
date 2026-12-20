import torch
import pyqcu.cann as cann
cann.force_use_npu = True   # Force the NPU decomposed-complex path on CPU (no hardware emulation, added after bug36)
import pyqcu.testing as T
T.test_npu_emulation()
