# Simple ONNX export example
import torch
from model import AgeRegressionModel
model = AgeRegressionModel(pretrained=False)
model.eval()
dummy = torch.randn(1,3,224,224)
torch.onnx.export(model, dummy, 'age_model.onnx', input_names=['input'], output_names=['age'])
print('Exported age_model.onnx')
