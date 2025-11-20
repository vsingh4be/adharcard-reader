import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import sys
import os

# --- Model Definitions (copied from notebook) ---
class BidirectionalLSTM(nn.Module):
    def __init__(self, nIn, nHidden, nOut):
        super(BidirectionalLSTM, self).__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, input):
        recurrent, _ = self.rnn(input)
        T, b, h = recurrent.size()
        t_rec = recurrent.view(T * b, h)
        output = self.embedding(t_rec)  # [T * b, nOut]
        output = output.view(T, b, -1)
        return output

class CRNN(nn.Module):
    def __init__(self, imgH, nc, nclass, nh, n_rnn=2, leakyRelu=False):
        super(CRNN, self).__init__()
        assert imgH % 16 == 0, 'imgH has to be a multiple of 16'

        ks = [3, 3, 3, 3, 3, 3, 2]
        ps = [1, 1, 1, 1, 1, 1, 0]
        ss = [1, 1, 1, 1, 1, 1, 1]
        nm = [64, 128, 256, 256, 512, 512, 512]

        cnn = nn.Sequential()
        def convRelu(i, batchNormalization=False):
            nIn = nc if i == 0 else nm[i - 1]
            nOut = nm[i]
            cnn.add_module('conv{0}'.format(i),
                           nn.Conv2d(nIn, nOut, ks[i], ss[i], ps[i]))
            if batchNormalization:
                cnn.add_module('batchnorm{0}'.format(i), nn.BatchNorm2d(nOut))
            if leakyRelu:
                cnn.add_module('relu{0}'.format(i),
                               nn.LeakyReLU(0.2, inplace=True))
            else:
                cnn.add_module('relu{0}'.format(i), nn.ReLU(True))

        convRelu(0)
        cnn.add_module('pooling{0}'.format(0), nn.MaxPool2d(2, 2))
        convRelu(1)
        cnn.add_module('pooling{0}'.format(1), nn.MaxPool2d(2, 2))
        convRelu(2, True)
        convRelu(3)
        cnn.add_module('pooling{0}'.format(2),
                       nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        convRelu(4, True)
        convRelu(5)
        cnn.add_module('pooling{0}'.format(3),
                       nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        convRelu(6, True)

        self.cnn = cnn
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, nh, nh),
            BidirectionalLSTM(nh, nh, nclass))

    def forward(self, input):
        conv = self.cnn(input)
        b, c, h, w = conv.size()
        assert h == 1, "the height of conv must be 1"
        conv = conv.squeeze(2)
        conv = conv.permute(2, 0, 1)
        output = self.rnn(conv)
        return output

def resize_normalize(img, imgH=32, imgW=100):
    img = img.resize((imgW, imgH), Image.BILINEAR)
    img = np.array(img)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0)
    img.sub_(0.5).div_(0.5)
    return img

def decode_prediction(preds, alphabet):
    preds_idx = preds.max(2)[1]
    preds_idx = preds_idx.transpose(1, 0).contiguous().view(-1)
    preds_str = []
    last_idx = 0
    for idx in preds_idx:
        idx = idx.item()
        if idx != 0 and idx != last_idx:
            preds_str.append(alphabet[idx - 1])
        last_idx = idx
    return "".join(preds_str)

import cv2
import re

def detect_text_regions(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,3))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    text_regions = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 20 and h > 10:
            text_regions.append((x, y, w, h))
    text_regions.sort(key=lambda r: r[1])
    return img, text_regions

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python single_inference.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    model_path = "crnn_aadhaar.pth"
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ/-: "
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_path):
        print("Model not found! Train it first.")
        sys.exit(1)

    nclass = len(alphabet) + 1
    model = CRNN(imgH=32, nc=1, nclass=nclass, nh=256)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
        
    model.to(device)
    model.eval()

    print(f"Processing full image: {image_path}")
    img, regions = detect_text_regions(image_path)
    if img is None:
        print("Could not read image.")
        sys.exit(1)
        
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    print(f"Found {len(regions)} text regions.")
    
    for i, (x, y, w, h) in enumerate(regions):
        crop = pil_img.crop((x, y, x+w, y+h))
        crop_gray = crop.convert('L')
        img_tensor = resize_normalize(crop_gray).unsqueeze(0).to(device)
        
        with torch.no_grad():
            preds = model(img_tensor)
            text = decode_prediction(preds, alphabet)
            
        if len(text.strip()) > 1:
            print(f"Region {i+1}: {text}")
