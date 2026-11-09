import logging
from pathlib import Path
import onnxruntime as ort
from .preprocess import letterbox
from .decode import decode

log=logging.getLogger(__name__)

class OrtDetector:
    def __init__(self, model_path, names=None, device="cpu", imgsz=640,
                 confidence=0.30, iou_threshold=0.45):
        path=Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}. Add your trained UAV ONNX model.")
        providers=["CPUExecutionProvider"]
        if device.lower() in ("cuda","gpu"):
            available=ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers=["CUDAExecutionProvider","CPUExecutionProvider"]
            else:
                log.warning("CUDA provider unavailable; falling back to CPU")
        self.session=ort.InferenceSession(str(path),providers=providers)
        inputs=self.session.get_inputs()
        if not inputs: raise RuntimeError("ONNX model has no input")
        self.input_name=inputs[0].name
        shape=inputs[0].shape
        self.imgsz=int(shape[2]) if len(shape)==4 and isinstance(shape[2],int) and shape[2]==shape[3] else int(imgsz)
        outputs=self.session.get_outputs()
        self.output_name=outputs[0].name if outputs else None
        self.names=names; self.confidence=confidence; self.iou_threshold=iou_threshold
        log.info("Loaded %s with providers %s",path,self.session.get_providers())

    def predict(self, frame):
        tensor,scale,pad_x,pad_y=letterbox(frame,self.imgsz)
        feeds={self.input_name:tensor}
        outputs=self.session.run([self.output_name],feeds) if self.output_name else self.session.run(None,feeds)
        return decode(outputs[0],scale,pad_x,pad_y,frame.shape,self.names,
                      self.confidence,self.iou_threshold,self.imgsz)
