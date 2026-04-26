
import os
import random
import numpy as np
from PIL import Image, ImageOps, ImageGrab
import cv2
import tkinter as tk
from tkinter import Canvas, Button, Label
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader


# CONFIG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "single_digit_cnn.pth"
EPOCHS = 5          # increase to 10-20 for much better accuracy (slow on CPU)
BATCH_SIZE = 128
NUM_DIGITS_MAX = 4  # maximum digits we accept from a single write
CANVAS_W = 540
CANVAS_H = 180
IMG_SIZE = 28


# SINGLE-DIGIT CNN
class SingleDigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 7x7
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

# TRAIN / LOAD MODEL
def train_and_save_model():
    print("Training single-digit classifier (MNIST)...")

    train_transform = transforms.Compose([
        transforms.RandomAffine(8, translate=(0.07,0.07), scale=(0.9,1.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    trainset = MNIST('./data', train=True, download=True, transform=train_transform)
    testset = MNIST('./data', train=False, download=True, transform=test_transform)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = SingleDigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        model.train()
        running = 0.0
        for imgs, labels in trainloader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        avg = running / len(trainloader)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in testloader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                preds = out.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{EPOCHS} - loss {avg:.4f} - test acc {acc:.2f}%")
    torch.save(model.state_dict(), MODEL_PATH)
    print("Saved model to", MODEL_PATH)
    return model

def load_or_train():
    model = SingleDigitCNN().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Loaded existing model:", MODEL_PATH)
    else:
        model = train_and_save_model()
    model.eval()
    return model


# IMAGE PREPROCESSING / SEGMENTATION

def preprocess_canvas_image(pil_img):
    """Return binary image (numpy) where digits are white (255) on black (0)."""
    gray = pil_img.convert('L')
    inverted = ImageOps.invert(gray)  # make strokes white on black
    arr = np.array(inverted)

    _, th = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3,3), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    return th

def find_digit_regions(binary_img):
    """Return list of bounding boxes (x,y,w,h) sorted left->right."""
    contours, _ = cv2.findContours(binary_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    h_img, w_img = binary_img.shape
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h < 100:
            continue
        x, y = max(0,x), max(0,y)
        boxes.append((x, y, w, h))
    # sort by x (left-to-right)
    boxes = sorted(boxes, key=lambda b: b[0])
    return boxes

def split_wide_box(binary_img, box):
    """If a bounding box is wide (likely contains >1 digits),
       split it into up to NUM_DIGITS_MAX small segments using a simple heuristic."""
    x, y, w, h = box
    roi = binary_img[y:y+h, x:x+w]
    est = min(NUM_DIGITS_MAX, max(1, int(round(w / float(h)))))

    if est <= 1:
        return [box]

    slices = []
    for i in range(est):
        sx = int(i * w / est)
        ex = int((i+1) * w / est) if i < est-1 else w
        sub = roi[:, sx:ex]

        if np.count_nonzero(sub) < 10:
            continue

        cols = np.where(sub.sum(axis=0) > 0)[0]
        rows = np.where(sub.sum(axis=1) > 0)[0]

        if cols.size == 0 or rows.size == 0:
            continue
        sx2 = sx + cols[0]
        ex2 = sx + cols[-1] + 1
        sy2 = y + rows[0]
        ey2 = y + rows[-1] + 1
        slices.append((x + sx2, sy2, ex2 - sx2, ey2 - sy2))
    return slices if len(slices) > 0 else [box]

def extract_and_prepare( binary_img, box ):
    """Crop the box from binary_img and convert to 28x28 tensor normalized like MNIST."""
    x, y, w, h = box
    crop = binary_img[y:y+h, x:x+w]
    # find tight bbox inside crop
    rows = np.where(crop.sum(axis=1) > 0)[0]
    cols = np.where(crop.sum(axis=0) > 0)[0]
    if rows.size == 0 or cols.size == 0:
        return None
    rmin, rmax = rows[0], rows[-1]
    cmin, cmax = cols[0], cols[-1]
    roi = crop[rmin:rmax+1, cmin:cmax+1]

    h_r, w_r = roi.shape
    if h_r > w_r:
        new_h = 20
        new_w = max(1, int(round((w_r * 20) / h_r)))
    else:
        new_w = 20
        new_h = max(1, int(round((h_r * 20) / w_r)))
    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pad_img = np.zeros((28,28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    pad_img[y_off:y_off+new_h, x_off:x_off+new_w] = resized

    tensor = torch.from_numpy(pad_img).float().div(255.0).unsqueeze(0).unsqueeze(0)
    tensor = (tensor - 0.5) / 0.5
    return tensor


# GUI + Prediction

class VariableDigitsGUI:
    def __init__(self, model):
        self.model = model
        self.app = ttk.Window(title="AI Digit Recognizer", themename="darkly", resizable=(False, False))
        self.app.geometry("700x500")

        title_label = ttk.Label(
            self.app,
            text="🧠 Handwritten Digit Recognizer",
            font=("Segoe UI", 20, "bold"),
            bootstyle="info"
        )
        title_label.pack(pady=15)

        sub_label = ttk.Label(
            self.app,
            text="Draw 1–4 digits below and click Predict",
            font=("Segoe UI", 12),
            foreground="white",
            bootstyle="secondary"
        )
        sub_label.pack(pady=(0, 10))

        self.canvas = Canvas(self.app, width=CANVAS_W, height=CANVAS_H, bg="white")
        self.canvas.pack(pady=8)
        self.canvas.configure(background="#D9D9D9")

        btn_frame = ttk.Frame(self.app)
        btn_frame.pack(pady=15)

        self.predict_btn = ttk.Button(btn_frame, text="🔮 Predict", command=self.on_predict, bootstyle="success-outline")
        self.predict_btn.pack(side="left", padx=10)
        self.clear_btn = ttk.Button(btn_frame, text="🧹 Clear", command=self.clear, bootstyle="danger-outline")
        self.clear_btn.pack(side="left", padx=10)

        self.result_label = ttk.Label(self.app, text="Result: ", font=("Consolas", 16, "bold"), bootstyle="light")
        self.result_label.pack(pady=15)

        footer = ttk.Label(self.app, text="Powered by PyTorch  ·  Designed by Team")
        footer.pack(side="bottom", pady=10)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset)

        self.last_x = None
        self.last_y = None
        self.app.mainloop()

    def paint(self, event):
        r = 12  # brush radius
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', width=0)

    def reset(self, event):
        self.last_x, self.last_y = None, None

    def clear(self):
        self.canvas.delete("all")
        self.result_label.config(text="Result: ")

    def on_predict(self):
        # grab canvas region
        x = self.app.winfo_rootx() + self.canvas.winfo_x()
        y = self.app.winfo_rooty() + self.canvas.winfo_y()
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()
        img = ImageGrab.grab().crop((x, y, x1, y1)).convert('L')
        binary = preprocess_canvas_image(img)  # white digits on black
        boxes = find_digit_regions(binary)

        refined = []
        for box in boxes:
            x,y,w,h = box
            if w*h < 300:
                continue
            if w > 1.4*h:  # wide -> maybe multiple digits inside
                parts = split_wide_box(binary, box)
                for p in parts:
                    refined.append(p)
            else:
                refined.append(box)

        if len(refined) == 0:
            self.result_label.config(text="No digits found — draw larger and spaced digits")
            return

        refined = sorted(refined, key=lambda b: b[0])
        refined = refined[:NUM_DIGITS_MAX]

        # extract and predict each
        digits = []
        for box in refined:
            tensor = extract_and_prepare(binary, box)
            if tensor is None:
                continue
            tensor = tensor.to(device)
            with torch.no_grad():
                out = self.model(tensor)
                pred = out.argmax(dim=1).item()
                digits.append(str(pred))
        if len(digits) == 0:
            self.result_label.config(text=f"Result: {''.join(digits)}", bootstyle="success")
        else:
            self.result_label.config(text="Predicted: " + "".join(digits))


if __name__ == "__main__":
    torch.set_num_threads(2)
    model = load_or_train()
    print("Model ready on device:", device)
    VariableDigitsGUI(model)
