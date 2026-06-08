# ==================== IMPORTS ==================== #
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import cv2

# PyTorch (OCT)
import torch
import torch.nn as nn
import torchvision.models as models

# ==================== SETUP ==================== #
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==================== LOAD MODELS ==================== #

# ---- FUNDUS MODEL (TF) ---- #
model_fundus = load_model('models/fundus_model_final.keras')

fundus_feat_extractor = Model(
    inputs=model_fundus.input,
    outputs=model_fundus.layers[-2].output
)

# ---- OCT MODEL (PYTORCH RESNET18) ---- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

resnet18 = models.resnet18(weights=None)

resnet18.fc = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 1)
)

resnet18.load_state_dict(
    torch.load("models/oct_model_resnet18_final.pth", map_location=device)
)

resnet18.to(device)
resnet18.eval()

# Feature extractor
oct_feat_extractor = nn.Sequential(*list(resnet18.children())[:-1])
oct_feat_extractor.to(device)
oct_feat_extractor.eval()

# ---- FUSION MODEL ---- #
fusion_model = load_model('models/fusion_model_hybrid.keras')

# ==================== PREPROCESS ==================== #

def fundus_preprocess(img):
    img = img.astype(np.uint8)
    green = img[:, :, 1]
    clahe = cv2.createCLAHE(2.0, (8,8))
    green = clahe.apply(green)
    img = np.stack((green,)*3, axis=-1)
    return img.astype(np.float32)

def oct_preprocess(img):
    img = img.astype(np.uint8)
    img = cv2.GaussianBlur(img, (3,3), 0)

    img = img / 255.0

    # ImageNet normalization (same as training)
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    img = (img - mean) / std

    return img.astype(np.float32)

# ==================== PROCESS IMAGE ==================== #

def process_image(img_path, mode):
    img = load_img(img_path, target_size=(224,224))
    img = img_to_array(img)

    if mode == "fundus":
        img = fundus_preprocess(img)
    else:
        img = oct_preprocess(img)

    img = img / 255.0
    return img

# ==================== PREDICTION FUNCTIONS ==================== #

# ---- FUNDUS ONLY ---- #
def predict_fundus(fundus_path):
    img = process_image(fundus_path, "fundus")
    img = np.expand_dims(img, axis=0)

    prob = model_fundus.predict(img, verbose=0)[0][0]

    return interpret_result(prob)


# ---- OCT ONLY ---- #
def predict_oct(oct_path):
    img = process_image(oct_path, "oct")

    img = np.transpose(img, (2,0,1))
    img = torch.tensor(img).float().unsqueeze(0).to(device)

    with torch.no_grad():
        prob = torch.sigmoid(resnet18(img)).item()

    return interpret_result(prob)


# ---- FUSION ---- #
def predict_fusion(fundus_path, oct_path):

    # Fundus
    img_f = process_image(fundus_path, "fundus")
    img_f = np.expand_dims(img_f, axis=0)
    fundus_feat = fundus_feat_extractor.predict(img_f, verbose=0)

    # OCT
    img_o = process_image(oct_path, "oct")
    img_o = np.transpose(img_o, (2,0,1))
    img_o = torch.tensor(img_o).float().unsqueeze(0).to(device)

    with torch.no_grad():
        oct_feat = oct_feat_extractor(img_o)
        oct_feat = oct_feat.view(oct_feat.size(0), -1)
        oct_feat = oct_feat.cpu().numpy()

    # Fusion
    fusion_input = np.concatenate([fundus_feat, oct_feat], axis=1)
    prob = fusion_model.predict(fusion_input, verbose=0)[0][0]

    return interpret_result(prob)


# ==================== DECISION LOGIC ==================== #

def interpret_result(pred_prob):

    healthy_prob = pred_prob
    armd_prob = 1 - pred_prob

    if armd_prob >= 0.6:
        return "ARMD", float(armd_prob)

    elif healthy_prob >= 0.6:
        return "Healthy", float(healthy_prob)

    else:
        return "Intermediate (Needs Clinical Review)", float(max(healthy_prob, armd_prob))


# ==================== ROUTES ==================== #

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    if request.method == 'POST':

        mode = request.form.get("mode")

        fundus_file = request.files.get('fundus_image')
        oct_file    = request.files.get('oct_image')

        fundus_path, oct_path = None, None

        if fundus_file:
            fundus_path = os.path.join(UPLOAD_FOLDER, fundus_file.filename)
            fundus_file.save(fundus_path)

        if oct_file:
            oct_path = os.path.join(UPLOAD_FOLDER, oct_file.filename)
            oct_file.save(oct_path)

        # ---- MODE HANDLING ---- #
        if mode == "fundus" and fundus_path:
            prediction, prob = predict_fundus(fundus_path)

        elif mode == "oct" and oct_path:
            prediction, prob = predict_oct(oct_path)

        elif mode == "fusion" and fundus_path and oct_path:
            prediction, prob = predict_fusion(fundus_path, oct_path)

        else:
            return render_template('predict.html', error="Please upload required images")
        
        return render_template(
    'predict.html',
    prediction=prediction,
    probability=f"{prob:.3f}",
    fundus_image=fundus_file.filename if fundus_file else None,
    oct_image=oct_file.filename if oct_file else None,
)

    return render_template('predict.html')


# ==================== RUN ==================== #
if __name__ == "__main__":
    app.run(debug=True)