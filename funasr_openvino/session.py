# -*- encoding: utf-8 -*-
import warnings
from pathlib import Path
from typing import List, Union

import numpy as np

try:
    import openvino as ov
except ImportError:
    raise ImportError(
        "Please install openvino: pip install openvino>=2024.0.0"
    )


class OpenVINOError(Exception):
    pass


# numpy dtype -> OpenVINO Type mapping (cached at module level)
_DTYPE_MAP = {
    np.dtype(np.float32): ov.Type.f32,
    np.dtype(np.int32): ov.Type.i32,
    np.dtype(np.float64): ov.Type.f64,
    np.dtype(np.int64): ov.Type.i64,
    np.dtype(np.bool_): ov.Type.boolean,
}


class OpenVINOInferSession:
    """Drop-in replacement for OrtInferSession, using OpenVINO backend."""

    def __init__(
        self,
        model_file,
        device_id="-1",
        intra_op_num_threads=4,
        performance_hint="LATENCY",
        cache_dir=None,
    ):
        self._verify_model(model_file)

        self._core = ov.Core()

        # Set CPU thread count
        self._core.set_property("CPU", {"INFERENCE_NUM_THREADS": str(intra_op_num_threads)})

        # Resolve device
        self._device = self._resolve_device(device_id, self._core)

        # Set performance hint
        self._core.set_property(self._device, {"PERFORMANCE_HINT": performance_hint})

        # Optional model cache for faster loading
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self._core.set_property(self._device, {"CACHE_DIR": str(cache_dir)})

        self._model_file = model_file
        self._compiled_shapes = None
        self._model = self._core.read_model(model_file)

        # Save original input names (before GPU compile may rename them)
        self._model_input_names = [p.get_any_name() for p in self._model.inputs]

        self.compiled_model = self._core.compile_model(self._model, self._device)
        self.infer_request = self.compiled_model.create_infer_request()

        self._input_names = [p.get_any_name() for p in self.compiled_model.inputs]
        self._output_names = [p.get_any_name() for p in self.compiled_model.outputs]

    def _resolve_device(self, device_id, core):
        """
        Resolve device from device_id.

        -1        -> CPU
        0+        -> GPU (fallback to CPU if unavailable)
        "CPU"     -> CPU
        "GPU"     -> GPU
        "AUTO"    -> AUTO
        "NPU"     -> NPU
        "GPU.X"   -> GPU with multi-tile
        """
        device_id = str(device_id)
        # Direct OpenVINO device names
        if device_id in ("CPU", "GPU", "AUTO", "NPU") or device_id.startswith("GPU."):
            return device_id
        # Numeric: -1 = CPU
        if device_id == "-1":
            return "CPU"
        # Numeric: 0+ = prefer GPU
        if "GPU" in core.available_devices:
            return "GPU"
        warnings.warn("GPU not available, falling back to CPU", RuntimeWarning)
        return "CPU"

    def __call__(
        self, input_content: List[np.ndarray], run_options=None
    ) -> List[np.ndarray]:
        input_dict = dict(zip(self._input_names, input_content))
        try:
            for name, arr in input_dict.items():
                tensor = self.infer_request.get_tensor(name)
                if tensor.data.shape != arr.shape:
                    # Dynamic-shape: create a new tensor with the correct shape
                    arr_cont = np.ascontiguousarray(arr)
                    ov_type = _DTYPE_MAP.get(arr_cont.dtype, ov.Type.f32)
                    ov_tensor = ov.Tensor(ov_type, arr_cont.shape)
                    ov_tensor.data[:] = arr_cont
                    self.infer_request.set_tensor(name, ov_tensor)
                else:
                    tensor.data[:] = arr
            self.infer_request.infer()
            return [
                self.infer_request.get_tensor(n).data.copy()
                for n in self._output_names
            ]
        except Exception as e:
            raise OpenVINOError("OpenVINO inference failed.") from e

    def get_input_names(self):
        return self._input_names

    def get_output_names(self):
        return self._output_names

    def reshape_and_compile(self, input_shapes: dict):
        """Reshape model inputs to fixed shapes and recompile.

        Used for GPU inference where dynamic shapes cause failures.
        Recompiles the model with fixed input shapes for each new
        audio length.

        Args:
            input_shapes: dict mapping input_name -> shape tuple.
                          e.g. {"speech": (1, 83, 560), "speech_lengths": (1,)}
                          Names should match the original ONNX model inputs.
        """
        model = self._core.read_model(self._model_file)

        shapes_dict = {
            name: ov.PartialShape([int(d) for d in shape])
            for name, shape in input_shapes.items()
        }
        model.reshape(shapes_dict)

        self.compiled_model = self._core.compile_model(model, self._device)
        self.infer_request = self.compiled_model.create_infer_request()
        self._input_names = [p.get_any_name() for p in self.compiled_model.inputs]
        self._output_names = [p.get_any_name() for p in self.compiled_model.outputs]
        self._compiled_shapes = input_shapes

    @property
    def is_gpu(self):
        return self._device == "GPU" or self._device.startswith("GPU.")

    @staticmethod
    def _verify_model(model_path):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} does not exist.")
        if not model_path.is_file():
            raise IsADirectoryError(f"{model_path} is not a file.")
