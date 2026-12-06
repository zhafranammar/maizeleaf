import json
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

class CornClassifier:
    def __init__(self, directory, mode=None):
        directory = Path(directory)
        self.meta = json.loads((directory / 'metadata.json').read_text())
        mode = mode or self.meta['selected_model']
        self.session = ort.InferenceSession(str(directory / self.meta['models'][mode]['onnx']), providers=['CPUExecutionProvider'])

    def predict(self, image):
        image = image.convert('RGB').resize(tuple(self.meta['input_size'][::-1]), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32) / 255.0
        x = (x - np.array(self.meta['mean'], dtype=np.float32)) / np.array(self.meta['std'], dtype=np.float32)
        x = np.ascontiguousarray(x.transpose(2,0,1)[None])
        logits = self.session.run(['logits'], {'image': x})[0][0]
        p = np.exp(logits - logits.max()); p /= p.sum()
        i = int(p.argmax())
        return {'label': self.meta['classes'][i], 'confidence': float(p[i]), 'scores': dict(zip(self.meta['classes'], map(float,p)))}
