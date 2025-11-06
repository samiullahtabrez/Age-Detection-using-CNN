from fastapi import FastAPI, File, UploadFile
import io
from PIL import Image
import torch
from model import AgeRegressionModel
import uvicorn
import torchvision.transforms as T
import numpy as np

app = FastAPI(title='Age Detection API')

# load model (expects checkpoint in ./checkpoints/best_epoch_*.pth)
MODEL_PATH = 'checkpoints/best_epoch_1.pth'  # replace with actual checkpoint

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = AgeRegressionModel(pretrained=False)
try:
    ck = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ck['model_state'])
    print('Loaded checkpoint', MODEL_PATH)
except Exception as e:
    print('Could not load checkpoint, running untrained model.', e)
model.to(device)
model.eval()

preprocess = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x).item()
    return {'age': float(pred)}

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
