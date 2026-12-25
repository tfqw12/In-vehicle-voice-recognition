"""NVIDIA Triton Python backend using the shared Qwen ASR engine."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        import faulthandler
        faulthandler.enable(all_threads=True)
        print("ASR_INIT_START", flush=True)
        root = Path(os.environ["ASR_PROJECT_ROOT"])
        sys.path.insert(0, str(root))
        from deployment.asr_engine import ASREngine
        print("ASR_INIT_ENGINE", flush=True)
        self.engine = ASREngine(root=root)
        print("ASR_INIT_READY", flush=True)

    def execute(self, requests):
        waves, languages, contexts = [], [], []
        for request in requests:
            audio = pb_utils.get_input_tensor_by_name(request, "AUDIO").as_numpy()
            lang = pb_utils.get_input_tensor_by_name(request, "LANGUAGE").as_numpy()
            context = pb_utils.get_input_tensor_by_name(request, "CONTEXT").as_numpy()
            if audio.shape[0] != 1:
                raise ValueError("Each client request must contain one waveform")
            waves.append(audio.reshape(-1))
            languages.append(lang.reshape(-1)[0].decode("utf8"))
            contexts.append(context.reshape(-1)[0].decode("utf8"))
        try:
            results = self.engine.transcribe_batch(waves, languages, contexts)
            return [pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("TEXT", np.asarray([[r["text"].encode("utf8")]], dtype=object)),
                pb_utils.Tensor("DETAILS", np.asarray([[json.dumps(r, ensure_ascii=False).encode("utf8")]], dtype=object)),
            ]) for r in results]
        except Exception as exc:
            return [pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc))) for _ in requests]
