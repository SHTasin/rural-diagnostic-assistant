import numpy as np
import onnxruntime as ort


class GemmaLoader:
    def __init__(self, model_path: str, use_quantized: bool = True):
        self.model_path = model_path
        providers = (
            ["CPUExecutionProvider"]
            if use_quantized
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def infer(self, image_tensor: np.ndarray, prompt: str) -> np.ndarray:
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: image_tensor[np.newaxis, ...]},
        )
        return outputs[0]
