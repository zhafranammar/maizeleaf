# Corn classifier deployment
Install `pip install -r requirements.txt`.

```python
from inference import CornClassifier
from PIL import Image
classifier = CornClassifier('.')
print(classifier.predict(Image.open('leaf.jpg')))
```
Load the classifier once at application startup. The checkpoint is selected by validation F1. Inputs outside the four known classes are not reliably rejected. This is an educational classifier, not a field-validated diagnostic tool.
