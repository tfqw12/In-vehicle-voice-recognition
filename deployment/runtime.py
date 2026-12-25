"""ORT CUDA and TensorRT runners with GPU I/O buffers and explicit synchronization."""
from pathlib import Path
import os
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


class ORTAudioRunner:
    def __init__(self, path=None, profile=False):
        import onnxruntime as ort
        ort.preload_dlls()
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('ORT CUDAExecutionProvider is required.')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_profiling = profile
        options.profile_file_prefix = str(ROOT / 'results/deployment/ort_profile')
        providers = [('CUDAExecutionProvider', {'user_compute_stream': str(torch.cuda.current_stream().cuda_stream),
                                               'use_tf32': '0'})]
        self.session = ort.InferenceSession(str(path or ROOT / 'artifacts/onnx/audio_encoder_fp32.onnx'),
                                           options, providers=providers)
        self.session.disable_fallback()
        if 'CUDAExecutionProvider' not in self.session.get_providers():
            raise RuntimeError(f'CUDA provider did not initialize: {self.session.get_providers()}')

    def __call__(self, input_features, valid_indices, attention_bias):
        inputs = [input_features.contiguous(), valid_indices.contiguous(), attention_bias.contiguous()]
        if any(t.device.type != 'cuda' for t in inputs):
            raise ValueError('ORT runner expects CUDA input tensors.')
        output = torch.empty((valid_indices.numel(), 1024), dtype=torch.float32, device='cuda')
        binding = self.session.io_binding()
        for name, tensor, dtype in zip(['input_features', 'valid_indices', 'attention_bias'], inputs,
                                       [np.float32, np.int64, np.float32]):
            binding.bind_input(name, 'cuda', 0, dtype, tuple(tensor.shape), tensor.data_ptr())
        binding.bind_output('audio_embeddings', 'cuda', 0, np.float32, tuple(output.shape), output.data_ptr())
        self.session.run_with_iobinding(binding)
        return output


class TRTAudioRunner:
    def __init__(self, path=None):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path or ROOT / 'artifacts/tensorrt/audio_encoder_fp16.engine').read_bytes())
        if self.engine is None:
            raise RuntimeError('TensorRT engine deserialization failed.')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT execution context creation failed.')

    def __call__(self, input_features, valid_indices, attention_bias):
        tensors = {'input_features': input_features.contiguous(),
                   'valid_indices': valid_indices.contiguous(), 'attention_bias': attention_bias.contiguous()}
        for name, tensor in tensors.items():
            if tensor.device.type != 'cuda':
                raise ValueError('TensorRT runner expects CUDA inputs.')
            if not self.context.set_input_shape(name, tuple(tensor.shape)):
                raise ValueError(f'TensorRT input shape rejected for {name}: {tuple(tensor.shape)}')
            self.context.set_tensor_address(name, tensor.data_ptr())
        shape = tuple(self.context.get_tensor_shape('audio_embeddings'))
        if any(d < 0 for d in shape):
            raise RuntimeError(f'Unresolved output shape {shape}')
        output = torch.empty(shape, dtype=torch.float32, device='cuda')
        self.context.set_tensor_address('audio_embeddings', output.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execute_async_v3 failed.')
        return output
