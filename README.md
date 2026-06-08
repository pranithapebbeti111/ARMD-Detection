# Feature Fusion-Based ARMD Classification Using Paired OCT and Fundus Images

## Overview

Age-Related Macular Degeneration (ARMD) is a leading cause of central vision loss among elderly individuals. Early detection and accurate staging are essential to prevent irreversible vision impairment.

This project presents an automated ARMD detection system using paired Optical Coherence Tomography (OCT) and Fundus images. The system leverages deep learning techniques to extract complementary information from both imaging modalities, improving diagnostic accuracy compared to traditional single-modality approaches.

The application is implemented using Flask and provides a simple web interface for uploading retinal images and obtaining ARMD predictions.

---

## Features

- Automated ARMD detection
- Multimodal analysis using OCT and Fundus images
- Deep learning-based classification
- Image preprocessing and augmentation
- Flask-based web application
- User-friendly prediction interface
- Improved performance through feature fusion

---

## Project Structure

```text
ARMD-Detection/
│
├── app.py
├── attentionAPP.py
├── requirements.txt
├── README.md
│
├── templates/
│   ├── base.html
│   ├── home.html
│   └── predict.html
│
├── static/
│   ├── style.css
│   └── uploads/
│
└── models/
    ├── model files (.pth/.h5)
```

---

## Methodology

1. Collect paired OCT and Fundus retinal images.
2. Apply image preprocessing and augmentation.
3. Extract modality-specific features using Convolutional Neural Networks.
4. Fuse features from both modalities.
5. Classify images into:
   - Normal
   - ARMD
6. Display prediction results through a web interface.

---

## Technologies Used

- Python
- Flask
- TensorFlow / Keras
- OpenCV
- NumPy
- Pillow
- HTML
- CSS

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/pranithapebbeti111/ARMD-Detection.git
cd ARMD-Detection
```

### Create Virtual Environment

```bash
python -m venv armd_env
```

### Activate Environment

Windows:

```bash
armd_env\Scripts\activate
```

Linux/Mac:

```bash
source armd_env/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## Model Files

The trained model files are not included in this repository because they exceed GitHub's file size limit.

Download the model files from the provided links

MobileNetV2(ARMD Detection using fundus images) - https://drive.google.com/file/d/133GB92-K8324_cmx2y0nK37PZeQWgtuF/view?usp=drive_link
ResNet18(ARMD Detection using OCT images) - https://drive.google.com/file/d/1C5J2k_gYhwpotewy0G16gxPJS3fGatMM/view?usp=drive_link
Fusion Model(ARMD Detection using fundus and OCT images) - https://drive.google.com/file/d/12TpPxF-7hFHFN-b6NrxRc4B5dQtajrWt/view?usp=drive_link

---

## Results

The multimodal approach combines information from OCT and Fundus images, enabling more reliable ARMD detection than single-modality systems.

Key advantages:

- Better feature representation
- Improved classification performance
- Robustness to image variations
- Clinical applicability for screening and diagnosis

---

## Future Enhancements

- ARMD severity grading
- Explainable AI visualization
- Mobile deployment
- Cloud-based diagnosis platform
- Integration with hospital information systems

---

## Author

Computer Vision and Deep Learning Project for Automated ARMD Detection using OCT and Fundus Images.
