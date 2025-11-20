import os
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

# Configuration
MODEL_PATH = "crnn_aadhaar.pth"
TEST_FOLDER = "testing"
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ/-: "
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Model Definitions (needed since we deleted model.py) ---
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

def main():
    # 1. Check if model and folder exist
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found. Train the model first.")
        return
    
    if not os.path.exists(TEST_FOLDER):
        print(f"Error: Testing folder '{TEST_FOLDER}' not found.")
        return

    # 2. Load Model
    print(f"Loading model from {MODEL_PATH}...")
    nclass = len(ALPHABET) + 1
    model = CRNN(imgH=32, nc=1, nclass=nclass, nh=256)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    model.to(DEVICE)
    model.eval()

    # 3. Run Inference
    print(f"\n{'Image Name':<30} | {'Predicted Text'}")
    print("-" * 60)
    
    images_found = False
    for img_name in sorted(os.listdir(TEST_FOLDER)):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            images_found = True
            img_path = os.path.join(TEST_FOLDER, img_name)
            
            try:
                # Preprocess
                image = Image.open(img_path).convert('L')
                image_tensor = resize_normalize(image).unsqueeze(0).to(DEVICE)
                
                # Predict
                with torch.no_grad():
                    preds = model(image_tensor)
                    predicted_text = decode_prediction(preds, ALPHABET)
                
                print(f"{img_name:<30} | {predicted_text}")
                
            except Exception as e:
                print(f"{img_name:<30} | Error: {e}")
    
    if not images_found:
        print(f"No images found in '{TEST_FOLDER}'. Please add .jpg or .png files.")

if __name__ == "__main__":
    main()
