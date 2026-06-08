from flask import Flask, render_template, request
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import cv2
import torch
import torch.nn as nn
import torchvision.models as models

# ------------------- Setup ------------------- #
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ------------------- Load Models ------------------- #

# Fundus (TensorFlow)
model_fundus = load_model('models/fundus_model_final.keras')

fundus_feat_extractor = Model(
    inputs=model_fundus.input,
    outputs=model_fundus.layers[-2].output
)

# OCT (PyTorch ResNet18)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

resnet18 = models.resnet18(weights=None)

resnet18.fc = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 1)
)

resnet18.load_state_dict(torch.load("models/oct_model_resnet18_final.pth", map_location=device))
resnet18.to(device)
resnet18.eval()

# Feature extractor (remove classifier)
oct_extractor = nn.Sequential(*list(resnet18.children())[:-1])
oct_extractor.to(device)
oct_extractor.eval()

# Attention Fusion Model
fusion_model = load_model('models/attention_hybrid_fusion_model.keras')

# ------------------- PREPROCESS ------------------- #

def fundus_preprocess(img):
    img = img.astype(np.uint8)
    green = img[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    green = clahe.apply(green)
    img = np.stack((green,)*3, axis=-1)
    return img.astype(np.float32)

def oct_preprocess(img):
    img = img.astype(np.uint8)
    img = cv2.GaussianBlur(img, (3,3), 0)
    return img.astype(np.float32)

# ------------------- PROCESS IMAGE ------------------- #

def process_image(img_path, mode):
    img = load_img(img_path, target_size=(224,224))
    img = img_to_array(img)

    if mode == "fundus":
        img = fundus_preprocess(img)
    else:
        img = oct_preprocess(img)

    img = img / 255.0
    return img

# ------------------- FEATURE EXTRACTION ------------------- #

def extract_oct_feature(img):
    img = np.transpose(img, (2,0,1))  # HWC → CHW
    img = torch.tensor(img).float().unsqueeze(0).to(device)

    with torch.no_grad():
        feat = oct_extractor(img)
        feat = feat.view(feat.size(0), -1)

    return feat.cpu().numpy()

# ------------------- PREDICTION FUNCTION ------------------- #

def predict(fundus_path, oct_path):

    # Preprocess
    Xf = process_image(fundus_path, "fundus")
    Xo = process_image(oct_path, "oct")

    Xf = np.expand_dims(Xf, axis=0)

    # Extract features
    fundus_feat = fundus_feat_extractor.predict(Xf, verbose=0)
    oct_feat    = extract_oct_feature(Xo)

    # Attention model takes TWO inputs
    pred_prob = fusion_model.predict([fundus_feat, oct_feat], verbose=0)[0][0]

    # ---- 3 CLASS LOGIC ---- #
    healthy_prob = pred_prob
    armd_prob = 1 - pred_prob

    if armd_prob >= 0.6:
        prediction = "ARMD"
        confidence = armd_prob

    elif healthy_prob >= 0.6:
        prediction = "Healthy"
        confidence = healthy_prob

    else:
        prediction = "Intermediate (Needs Clinical Review)"
        confidence = max(healthy_prob, armd_prob)

    return prediction, float(confidence)

# ------------------- ROUTES ------------------- #

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict_page():

    if request.method == 'POST':
        fundus_file = request.files.get('fundus_image')
        oct_file    = request.files.get('oct_image')

        if fundus_file and oct_file:

            fundus_path = os.path.join(UPLOAD_FOLDER, fundus_file.filename)
            oct_path    = os.path.join(UPLOAD_FOLDER, oct_file.filename)

            fundus_file.save(fundus_path)
            oct_file.save(oct_path)

            prediction, prob = predict(fundus_path, oct_path)

            return render_template(
                'predict.html',
                prediction=prediction,
                probability=f"{prob:.3f}",
                fundus_image=fundus_file.filename,
                oct_image=oct_file.filename
            )

    return render_template('predict.html')

# ------------------- RUN ------------------- #
if __name__ == "__main__":
    app.run(debug=True)