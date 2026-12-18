"""
Flower Atlas
------------
Flower classification (ResNet18 transfer learning) + Natural Language Generation.

Pipeline:
  photo -> (optional CLIP flower check) -> ResNet18 (class + confidence)
        -> Grad-CAM (where the model looked) -> colour palette from the pixels
        -> knowledge base + growing season data
        -> NLG engine (confidence-aware, English / Urdu, brief / detailed)
        -> optional neural caption (BLIP)

Run:  python -m streamlit run flower_atlas.py
"""
import os
import io
import copy
import time
import html
import random
import hashlib
import colorsys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import datasets
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv

# ============================================================
# CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "./data/flowers"
MODEL_PATH = "flower_resnet18.pth"
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LR = 3e-4
PATIENCE = 5
SEED = 42

# Must match the alphabetical folder order that ImageFolder uses
CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
NUM_CLASSES = len(CLASSES)

torch.manual_seed(SEED)

st.set_page_config(page_title="Flower Atlas", page_icon="🌼", layout="wide")

# ============================================================
# TRANSFORMS
# ============================================================
NORM_MEAN, NORM_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

test_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

# ============================================================
# DATA
# ============================================================
class WrappedDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset, self.transform = subset, transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return self.transform(img), label


def prepare_data():
    dataset = datasets.ImageFolder(DATA_DIR)
    if len(dataset.classes) != NUM_CLASSES:
        raise RuntimeError(f"Expected {NUM_CLASSES} class folders, found {dataset.classes}")

    train_len = int(0.8 * len(dataset))
    val_len = int(0.1 * len(dataset))
    test_len = len(dataset) - train_len - val_len

    train_s, val_s, test_s = random_split(
        dataset, [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(WrappedDataset(train_s, train_tf), BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(WrappedDataset(val_s, test_tf), BATCH_SIZE)
    test_loader = DataLoader(WrappedDataset(test_s, test_tf), BATCH_SIZE)
    return train_loader, val_loader, test_loader

# ============================================================
# MODEL
# ============================================================
class FlowerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.fc = nn.Linear(self.model.fc.in_features, NUM_CLASSES)

    def forward(self, x):
        return self.model(x)


def train_model():
    model = FlowerModel().to(DEVICE)
    train_loader, val_loader, _ = prepare_data()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_loss, patience_counter = float("inf"), 0
    best_weights = copy.deepcopy(model.state_dict())
    bar = st.progress(0.0, text="Training the model for the first time…")

    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                val_loss += loss_fn(model(x), y).item()
        val_loss /= len(val_loader)
        bar.progress((epoch + 1) / EPOCHS,
                     text=f"Epoch {epoch + 1} of {EPOCHS}, validation loss {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss, patience_counter = val_loss, 0
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    bar.empty()
    model.load_state_dict(best_weights)
    return model


@st.cache_resource(show_spinner=False)
def load_model():
    model = FlowerModel().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    else:
        model = train_model()
    model.eval()
    return model


model = load_model()

# ============================================================
# PREDICTION + EXPLAINABILITY
# ============================================================
def preprocess(image):
    return test_tf(image).unsqueeze(0).to(DEVICE)


def predict(image):
    with torch.no_grad():
        probs = F.softmax(model(preprocess(image)), dim=1)[0]
    top = torch.topk(probs, k=3)
    return [(CLASSES[i], float(p)) for i, p in zip(top.indices.tolist(), top.values.tolist())]


def grad_cam(image, class_name):
    """Grad-CAM on the last ResNet block: which regions drove the prediction."""
    class_idx = CLASSES.index(class_name)
    x = preprocess(image)
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = model.model.layer4[-1].register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            model.zero_grad()
            model(x)[0, class_idx].backward()
    finally:
        handle.remove()

    act = store["act"].detach()[0]
    grad = store["grad"].detach()[0]
    weights = grad.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * act).sum(0))
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy()


def overlay_heatmap(image, cam, alpha=0.65):
    base = image.copy()
    base.thumbnail((720, 720))
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    heat = np.asarray(heat).astype(np.float32) / 255.0
    colored = matplotlib.colormaps["magma"](heat)[..., :3] * 255
    w = (alpha * heat)[..., None]
    out = np.asarray(base).astype(np.float32) * (1 - w) + colored * w
    return Image.fromarray(out.astype(np.uint8))


@st.cache_data(show_spinner=False, max_entries=32)
def analyse(img_bytes):
    """Everything that depends only on the image (cached per upload)."""
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    preds = predict(image)
    cam = grad_cam(image, preds[0][0])
    return preds, cam, extract_palette(image)

# ============================================================
# COLOUR ANALYSIS
# ============================================================
COLOR_UR = {
    "red": "سرخ", "pink": "گلابی", "orange": "نارنجی", "yellow": "پیلا",
    "green": "سبز", "blue": "نیلا", "purple": "جامنی", "white": "سفید",
    "gray": "سرمئی", "brown": "بھورا", "dark brown": "گہرا بھورا",
}


def color_name(r, g, b):
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    h *= 360
    if v < 0.25:
        return "dark brown"
    if s < 0.12:
        return "white" if v > 0.75 else "gray"
    if v < 0.5 and 10 <= h < 50:
        return "brown"
    if h < 12 or h >= 345:
        return "pink" if (s < 0.5 and v > 0.6) else "red"
    if h < 40:
        return "orange"
    if h < 68:
        return "yellow"
    if h < 165:
        return "green"
    if h < 260:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def extract_palette(image, k=4):
    """Dominant non-foliage colours of the central part of the photo (k-means)."""
    img = image.copy()
    img.thumbnail((160, 160))
    arr = np.asarray(img).astype(np.float32) / 255.0
    h, w, _ = arr.shape
    px = arr[int(h * .15):int(h * .85), int(w * .15):int(w * .85)].reshape(-1, 3)

    hsv = rgb_to_hsv(px)
    hue = hsv[:, 0] * 360
    foliage = (hue >= 70) & (hue < 165) & (hsv[:, 1] > 0.2)
    px = px[~foliage & (hsv[:, 2] > 0.15)]
    if len(px) < 50:
        return []

    rng = np.random.default_rng(0)
    centers = px[rng.choice(len(px), size=min(k, len(px)), replace=False)].copy()
    for _ in range(12):
        labels = ((px[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
        for j in range(len(centers)):
            if (labels == j).any():
                centers[j] = px[labels == j].mean(0)
    counts = np.bincount(labels, minlength=len(centers))

    merged = {}
    for c, n in zip(centers, counts):
        rgb = (c * 255).astype(int)
        name = color_name(*rgb)
        if name not in merged:
            merged[name] = {"count": 0, "rgb": rgb, "biggest": 0}
        merged[name]["count"] += int(n)
        if n > merged[name]["biggest"]:
            merged[name]["biggest"], merged[name]["rgb"] = int(n), rgb

    total = max(counts.sum(), 1)
    palette = [
        {"name": n, "hex": "#%02x%02x%02x" % tuple(d["rgb"]), "share": d["count"] / total}
        for n, d in merged.items()
    ]
    palette.sort(key=lambda p: p["share"], reverse=True)
    strong = [p for p in palette if p["share"] >= 0.08]
    return strong or palette[:1]

# ============================================================
# KNOWLEDGE BASE (English + Urdu)
# ============================================================
KB = {
    "daisy": {
        "en": {
            "name": "daisy",
            "petals": "narrow white petals arranged like rays around a bright yellow centre",
            "leaves": "small, spoon-shaped green leaves close to the base of the plant",
            "habitat": "lawns, meadows and roadsides",
            "fact": "Daisies close their petals at night and open again with the morning sun.",
        },
        "ur": {
            "name": "ڈیزی",
            "petals": "پیلے مرکز کے گرد پھیلی ہوئی باریک سفید پنکھڑیاں",
            "leaves": "پودے کی جڑ کے قریب چھوٹے، چمچ نما سبز پتے",
            "habitat": "لان، چراگاہوں اور سڑکوں کے کناروں",
            "fact": "ڈیزی رات کو اپنی پنکھڑیاں بند کر لیتی ہے اور صبح سورج کے ساتھ دوبارہ کھل جاتی ہے۔",
        },
    },
    "dandelion": {
        "en": {
            "name": "dandelion",
            "petals": "many thin, golden-yellow petals packed into a fluffy round head",
            "leaves": "long, jagged, tooth-edged green leaves growing in a rosette",
            "habitat": "open fields, gardens and grassy areas",
            "fact": "After flowering, it turns into a white puffball of seeds carried away by the wind.",
        },
        "ur": {
            "name": "ڈینڈیلائن",
            "petals": "گول، گھنے سر میں سجی ہوئی بے شمار باریک سنہری پیلی پنکھڑیاں",
            "leaves": "گلاب نما ترتیب میں اگنے والے لمبے، دندانے دار سبز پتے",
            "habitat": "کھلے کھیتوں، باغات اور گھاس والے علاقوں",
            "fact": "پھول کے بعد یہ سفید روئی جیسے بیجوں کا گولا بن جاتا ہے جسے ہوا اڑا لے جاتی ہے۔",
        },
    },
    "rose": {
        "en": {
            "name": "rose",
            "petals": "soft, overlapping petals layered in a spiral cup shape",
            "leaves": "glossy, serrated green leaves growing on thorny stems",
            "habitat": "gardens and cultivated landscapes",
            "fact": "Roses have been cultivated for thousands of years and come in hundreds of varieties.",
        },
        "ur": {
            "name": "گلاب",
            "petals": "پیالہ نما شکل میں تہہ در تہہ نرم پنکھڑیاں",
            "leaves": "کانٹے دار تنے پر اگنے والے چمکدار، کنگرے دار سبز پتے",
            "habitat": "باغات اور کاشت شدہ علاقوں",
            "fact": "گلاب ہزاروں سال سے اگایا جا رہا ہے اور اس کی سینکڑوں اقسام ہیں۔",
        },
    },
    "sunflower": {
        "en": {
            "name": "sunflower",
            "petals": "large bright-yellow petals surrounding a big dark brown centre",
            "leaves": "broad, heart-shaped, rough green leaves on a tall, thick stem",
            "habitat": "open, sunny fields and farms",
            "fact": "Young sunflowers follow the sun across the sky, a behaviour called heliotropism.",
        },
        "ur": {
            "name": "سورج مکھی",
            "petals": "بھورے بڑے مرکز کے گرد پھیلی ہوئی بڑی چمکدار پیلی پنکھڑیاں",
            "leaves": "لمبے موٹے تنے پر اگنے والے چوڑے، دل نما، کھردرے سبز پتے",
            "habitat": "کھلے، دھوپ والے میدانوں اور کھیتوں",
            "fact": "نوجوان سورج مکھی دن بھر سورج کی سمت میں مڑتا رہتا ہے۔",
        },
    },
    "tulip": {
        "en": {
            "name": "tulip",
            "petals": "smooth, cup-shaped petals forming a neat bloom on a single stem",
            "leaves": "long, narrow, waxy green leaves growing from the base",
            "habitat": "spring gardens and flower beds",
            "fact": "In 17th-century Holland, tulips were so valuable that they were traded like currency.",
        },
        "ur": {
            "name": "ٹیولپ",
            "petals": "ایک تنے پر سجا ہوا ہموار، پیالہ نما پھول",
            "leaves": "جڑ سے نکلنے والے لمبے، پتلے، موم جیسے سبز پتے",
            "habitat": "بہار کے باغات اور کیاریوں",
            "fact": "سترہویں صدی کے ہالینڈ میں ٹیولپ اتنے قیمتی تھے کہ انہیں کرنسی کی طرح بیچا جاتا تھا۔",
        },
    },
}

# ============================================================
# GROWING SEASON DATA (months are for the Northern Hemisphere)
# peak = main blooming months, also = months with some flowers
# ============================================================
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

GROW = {
    "daisy": {
        "peak": [4, 5, 6, 7, 8], "also": [3, 9, 10],
        "en": {
            "season": "spring and summer",
            "bloom": "from April to August",
            "regions": "Europe and western Asia, and widespread on lawns and meadows in North America, Australia and New Zealand",
            "tip": "Cool, moist conditions in full sun or light shade.",
        },
        "ur": {
            "season": "بہار اور گرمی",
            "bloom": "اپریل سے اگست تک",
            "regions": "یورپ اور مغربی ایشیا، نیز شمالی امریکہ، آسٹریلیا اور نیوزی لینڈ",
            "tip": "ٹھنڈے، نم موسم اور دھوپ یا ہلکے سائے میں اچھی اگتی ہے۔",
        },
    },
    "dandelion": {
        "peak": [4, 5], "also": [3, 6, 7, 8, 9, 10],
        "en": {
            "season": "spring",
            "bloom": "in April and May, with a few flowers from March to October",
            "regions": "Europe and Asia, and common in temperate regions around the world",
            "tip": "Full sun and almost any soil. It tolerates cold well.",
        },
        "ur": {
            "season": "بہار",
            "bloom": "اپریل اور مئی میں (مارچ سے اکتوبر تک چند پھول بھی)",
            "regions": "یورپ اور ایشیا، نیز دنیا بھر کے معتدل علاقے",
            "tip": "تیز دھوپ اور تقریباً ہر قسم کی مٹی میں اگتا ہے اور سردی برداشت کر لیتا ہے۔",
        },
    },
    "rose": {
        "peak": [5, 6, 7, 8], "also": [4, 9, 10],
        "en": {
            "season": "late spring to autumn",
            "bloom": "from May to August, with some flowers in April, September and October",
            "regions": "Asia, Europe and North America in the wild, and gardens all over the world",
            "tip": "At least six hours of sun a day and well-drained soil.",
        },
        "ur": {
            "season": "بہار کے آخر سے خزاں تک",
            "bloom": "مئی سے اگست تک (اپریل، ستمبر اور اکتوبر میں بھی کچھ پھول)",
            "regions": "جنگلی صورت میں ایشیا، یورپ اور شمالی امریکہ، اور باغات کے طور پر دنیا بھر",
            "tip": "روزانہ کم از کم چھ گھنٹے دھوپ اور اچھی نکاسی والی مٹی پسند کرتا ہے۔",
        },
    },
    "sunflower": {
        "peak": [7, 8, 9], "also": [6, 10],
        "en": {
            "season": "summer",
            "bloom": "from July to September",
            "regions": "North America, where it is native, and grown as a crop in Ukraine, Russia, Argentina and China",
            "tip": "Full sun and warm soil. Seeds are sown in spring.",
        },
        "ur": {
            "season": "گرمی",
            "bloom": "جولائی سے ستمبر تک",
            "regions": "شمالی امریکہ (اصل وطن) اور بطور فصل یوکرین، روس، ارجنٹائن اور چین",
            "tip": "تیز دھوپ اور گرم مٹی چاہیے؛ بیج بہار میں بوئے جاتے ہیں۔",
        },
    },
    "tulip": {
        "peak": [3, 4, 5], "also": [],
        "en": {
            "season": "spring",
            "bloom": "from March to May",
            "regions": "Central Asia and Turkey, where it is native, and famously the Netherlands",
            "tip": "Bulbs are planted in autumn and need a cold winter to bloom in spring.",
        },
        "ur": {
            "season": "بہار",
            "bloom": "مارچ سے مئی تک",
            "regions": "وسطی ایشیا اور ترکی (اصل وطن) اور ہالینڈ",
            "tip": "بلب خزاں میں لگائے جاتے ہیں اور بہار میں کھلنے کے لیے سرد سردی چاہیے۔",
        },
    },
}

# ============================================================
# NLG ENGINE
# ============================================================
def _join(items, lang):
    if not items:
        return ""
    sep, last = ("، ", " اور ") if lang == "ur" else (", ", " and ")
    return items[0] if len(items) == 1 else sep.join(items[:-1]) + last + items[-1]


def generate_sections(flower, conf, palette, runner_up, lang, seed):
    """
    Classic three-stage NLG:
      1. content determination  - decide which facts to say (depends on confidence)
      2. sentence planning      - order the facts
      3. surface realisation    - turn them into fluent sentences (with variation)
    Returns a dict of named sentences so the UI can show brief or detailed output.
    """
    rng = random.Random(seed)
    kb = KB[flower][lang]
    g = GROW[flower][lang]
    names = [COLOR_UR.get(p["name"], p["name"]) if lang == "ur" else p["name"] for p in palette[:3]]
    colors = _join(names, lang)
    runner = KB[runner_up][lang]["name"] if runner_up else ""
    s = {}

    if lang == "en":
        if conf >= 0.90:
            s["opener"] = rng.choice([
                f"This photo clearly shows a {kb['name']}.",
                f"The model is highly confident that this is a {kb['name']}.",
            ])
        elif conf >= 0.60:
            s["opener"] = rng.choice([
                f"This most likely shows a {kb['name']}.",
                f"This appears to be a {kb['name']}.",
            ])
        else:
            s["opener"] = f"This could be a {kb['name']}, but the model is not very sure."

        if colors:
            s["appearance"] = rng.choice([
                f"Its dominant colours are {colors}, and the bloom has {kb['petals']}.",
                f"The photo is dominated by {colors} tones, with {kb['petals']}.",
            ])
        else:
            s["appearance"] = f"The bloom has {kb['petals']}."
        s["leaves"] = f"Its foliage typically consists of {kb['leaves']}."
        s["habitat"] = f"It is commonly found in {kb['habitat']}."
        s["season"] = f"Its main season is {g['season']}, and it blooms mostly {g['bloom']}."
        s["regions"] = f"It is found most in {g['regions']}."
        s["fact"] = kb["fact"]
        if conf < 0.60 and runner:
            s["note"] = f"It may also resemble a {runner}, so a clearer photo could help."
    else:
        if conf >= 0.90:
            s["opener"] = f"اس تصویر میں واضح طور پر {kb['name']} نظر آ رہا ہے۔"
        elif conf >= 0.60:
            s["opener"] = f"غالباً یہ {kb['name']} کی تصویر ہے۔"
        else:
            s["opener"] = f"یہ {kb['name']} ہو سکتا ہے، لیکن ماڈل کو زیادہ یقین نہیں۔"
        s["appearance"] = (f"پھول میں {colors} رنگ نمایاں ہیں اور اس کی پنکھڑیاں: {kb['petals']}۔"
                           if colors else f"اس کی پنکھڑیاں: {kb['petals']}۔")
        s["leaves"] = f"اس کے پتے عموماً ایسے ہوتے ہیں: {kb['leaves']}۔"
        s["habitat"] = f"یہ عام طور پر {kb['habitat']} میں پایا جاتا ہے۔"
        s["season"] = f"اس کا بنیادی موسم {g['season']} ہے اور یہ زیادہ تر {g['bloom']} کھلتا ہے۔"
        s["regions"] = f"یہ سب سے زیادہ {g['regions']} میں پایا جاتا ہے۔"
        s["fact"] = kb["fact"]
        if conf < 0.60 and runner:
            s["note"] = f"یہ {runner} سے بھی ملتا جلتا ہو سکتا ہے، اس لیے زیادہ صاف تصویر مددگار ہوگی۔"
    return s


def compose(sections, detail):
    order = ["opener", "appearance"] if detail == "Brief" else \
        ["opener", "appearance", "leaves", "habitat", "season", "regions", "fact"]
    if "note" in sections:
        order.append("note")
    return " ".join(sections[k] for k in order if k in sections)


@st.cache_resource(show_spinner="Loading the captioning model…")
def load_captioner():
    from transformers import BlipProcessor, BlipForConditionalGeneration
    name = "Salesforce/blip-image-captioning-base"
    return BlipProcessor.from_pretrained(name), BlipForConditionalGeneration.from_pretrained(name).to(DEVICE).eval()


def neural_caption(image):
    processor, cap_model = load_captioner()
    inputs = processor(image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = cap_model.generate(**inputs, max_new_tokens=30)
    return processor.decode(out[0], skip_special_tokens=True)


@st.cache_resource(show_spinner="Loading the flower checker…")
def load_clip():
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-base-patch32"
    return CLIPProcessor.from_pretrained(name), CLIPModel.from_pretrained(name).to(DEVICE).eval()


@st.cache_data(show_spinner=False, max_entries=32)
def flower_check(img_bytes):
    """
    Open-set guard. The classifier can only choose among 5 flowers, so it will label
    ANYTHING (a face, a car) as one of them. CLIP zero-shot asks first: is this a flower?
    Returns (probability it is a flower, best matching label) or None if CLIP is unavailable.
    """
    try:
        processor, clip = load_clip()
    except Exception:
        return None
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    labels = ["a photo of a flower", "a photo of a person", "a photo of an animal",
              "a photo of a building", "a photo of food", "a photo of a landscape",
              "a photo of a vehicle", "a photo of an everyday object"]
    inputs = processor(text=labels, images=image, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        probs = clip(**inputs).logits_per_image.softmax(dim=1)[0]
    best = int(probs.argmax())
    return float(probs[0]), labels[best].replace("a photo of ", "")

# ============================================================
# STYLE
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,800&family=Figtree:wght@400;500;600&display=swap');
:root{--paper:#F2F4EF;--ink:#1D2B22;--meadow:#3F6B4B;--plum:#7B2C5A;--pollen:#E2B33C;--mist:#DDE4DA;}
.stApp{background:var(--paper);color:var(--ink);font-family:'Figtree',sans-serif;}
.block-container{padding-top:2.2rem;max-width:1180px;}
h1,h2,h3{font-family:'Fraunces',serif!important;color:var(--ink);letter-spacing:-0.01em;}
[data-testid="stSidebar"]{background:#E4EADF;}
.hero{padding:1.2rem 0 1.6rem 0;}
.hero h1{font-size:3.4rem;font-weight:800;margin:0;line-height:1.05;}
.hero p{font-size:1.1rem;max-width:34rem;margin:.6rem 0 0 0;color:#3b4a41;}
.name{font-family:'Fraunces',serif;font-size:3rem;font-weight:800;line-height:1;margin:.2rem 0 .2rem 0;text-transform:capitalize;}
.sub{color:#4a5a50;font-size:1.02rem;margin-bottom:1rem;}
.strip{display:flex;height:58px;border-radius:14px;overflow:hidden;border:1px solid rgba(29,43,34,.18);}
.strip span{display:block;}
.legend{display:flex;flex-wrap:wrap;gap:.4rem 1rem;margin:.55rem 0 1.4rem 0;font-size:.92rem;}
.legend i{display:inline-block;width:.8rem;height:.8rem;border-radius:50%;margin-right:.35rem;vertical-align:-1px;border:1px solid rgba(0,0,0,.2);}
.barrow{display:grid;grid-template-columns:7rem 1fr 4rem;align-items:center;gap:.7rem;margin:.35rem 0;font-size:.95rem;}
.bar{height:10px;background:var(--mist);border-radius:6px;overflow:hidden;}
.bar i{display:block;height:100%;background:var(--meadow);border-radius:6px;}
.bar.top i{background:var(--plum);}
.barrow b{text-align:right;font-weight:600;}
dl.facts{margin:1rem 0 0 0;}
dl.facts div{border-left:3px solid var(--pollen);padding:.15rem 0 .15rem .8rem;margin:.5rem 0;}
dl.facts dt{font-weight:600;font-size:.9rem;color:var(--meadow);}
dl.facts dd{margin:0;}
.cal{display:grid;grid-template-columns:repeat(12,1fr);gap:4px;margin:.6rem 0 .3rem 0;}
.cal .mo{border-radius:8px;padding:.5rem 0;text-align:center;font-size:.78rem;font-weight:600;background:var(--mist);color:#5b6a60;}
.cal .mo.peak{background:var(--pollen);color:var(--ink);}
.cal .mo.also{background:#F1E3B3;color:var(--ink);}
.urdu{direction:rtl;text-align:right;font-size:1.25rem;line-height:2.1;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif;}
.desc{font-size:1.08rem;line-height:1.7;max-width:44rem;}
.stButton>button,.stDownloadButton>button{border-radius:999px;border:1.5px solid var(--meadow);background:transparent;color:var(--meadow);font-weight:600;}
.stButton>button:hover,.stDownloadButton>button:hover{background:var(--meadow);color:#fff;border-color:var(--meadow);}
:focus-visible{outline:3px solid var(--plum)!important;outline-offset:2px;}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important;}}
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("Settings")
    lang_label = st.selectbox("Description language", ["English", "اردو (Urdu)"])
    lang = "en" if lang_label == "English" else "ur"
    detail = st.radio("Description length", ["Detailed", "Brief"], horizontal=True)
    show_cam = st.toggle("Show where the model looked", value=True,
                         help="Grad-CAM heatmap of the regions that influenced the prediction.")
    use_blip = st.toggle("Add a neural caption (BLIP)", value=False,
                         help="Needs `pip install transformers`. Downloads about 1 GB on first use.")
    use_gate = st.toggle("Check the photo is a flower first", value=True,
                         help="Uses CLIP (about 600 MB download once, needs `pip install transformers`).")
    threshold = st.slider("Reject if confidence is below", 0.30, 0.95, 0.80, 0.05,
                          help="Photos below this are treated as not one of the five flowers.")
    st.caption(f"Running on {'GPU' if DEVICE.type == 'cuda' else 'CPU'}. "
               f"Supported flowers: {', '.join(CLASSES)}.")

# ============================================================
# PAGE
# ============================================================
st.markdown(
    '<div class="hero"><h1>Flower Atlas</h1>'
    "<p>Show it a flower. It tells you what it is, what it looks like, "
    "when it blooms, and which part of the photo it used to decide.</p></div>",
    unsafe_allow_html=True,
)

tab_id, tab_perf, tab_about = st.tabs(["Identify a flower", "Model performance", "How it works"])

# ---------------------------- Identify ----------------------------
with tab_id:
    source = st.radio("Image source", ["Upload a photo", "Use the camera"],
                      horizontal=True, label_visibility="collapsed")
    if source == "Upload a photo":
        file = st.file_uploader("Upload a flower photo", ["jpg", "jpeg", "png"],
                                label_visibility="collapsed")
    else:
        file = st.camera_input("Take a photo of a flower", label_visibility="collapsed")

    if not file:
        st.info("Drop in a photo of a daisy, dandelion, rose, sunflower or tulip to begin.")
    else:
        data = file.getvalue()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        with st.spinner("Looking closely…"):
            preds, cam, palette = analyse(data)
        flower, conf = preds[0]
        img_id = hashlib.md5(data).hexdigest()
        seed = int(img_id[:8], 16)

        reject = None
        if use_gate:
            check = flower_check(data)
            if check is None:
                st.sidebar.caption("Flower checker unavailable (install transformers). Using confidence only.")
            elif check[0] < 0.5:
                reject = f"This looks like **{check[1]}**, not a flower."
        if reject is None and conf < threshold:
            reject = (f"The model is only {conf * 100:.0f}% sure, so this is probably not one of "
                      "the five supported flowers.")

        if reject:
            c1, c2 = st.columns([5, 6], gap="large")
            c1.image(image, use_container_width=True)
            with c2:
                st.error(reject + " Try a clear, close-up photo of a daisy, dandelion, rose, "
                         "sunflower or tulip.")
                with st.expander("See the model's best guess anyway"):
                    for cls, prob in preds:
                        st.write(f"{cls.capitalize()}: {prob * 100:.1f}%")
        else:
            col_img, col_res = st.columns([5, 6], gap="large")

            # ---- left: photo / attention map
            with col_img:
                if show_cam:
                    view = st.radio("View", ["Photo", "Where the model looked"],
                                    horizontal=True, label_visibility="collapsed")
                else:
                    view = "Photo"
                if view == "Photo":
                    st.image(image, use_container_width=True)
                else:
                    st.image(overlay_heatmap(image, cam), use_container_width=True)
                    st.caption("Brighter areas influenced the prediction most.")

            # ---- right: results
            with col_res:
                st.markdown(f'<div class="name">{html.escape(flower)}</div>'
                            f'<div class="sub">{conf * 100:.1f}% confident</div>', unsafe_allow_html=True)

                if palette:
                    strip = "".join(f'<span style="flex:{p["share"]:.3f};background:{p["hex"]}"></span>'
                                    for p in palette)
                    legend = "".join(f'<span><i style="background:{p["hex"]}"></i>'
                                     f'{html.escape(p["name"].capitalize())} {p["share"] * 100:.0f}%</span>'
                                     for p in palette)
                    st.markdown(f'<div class="strip" role="img" aria-label="Colour palette from your photo">'
                                f'{strip}</div><div class="legend">{legend}</div>', unsafe_allow_html=True)

                bars = ""
                for i, (cls, prob) in enumerate(preds):
                    bars += (f'<div class="barrow"><span>{html.escape(cls.capitalize())}</span>'
                             f'<div class="bar{" top" if i == 0 else ""}"><i style="width:{prob * 100:.1f}%"></i></div>'
                             f'<b>{prob * 100:.1f}%</b></div>')
                st.markdown(bars, unsafe_allow_html=True)

                st.subheader("Description")
                sections = generate_sections(flower, conf, palette, preds[1][0], lang, seed)
                text = compose(sections, detail)

                if lang == "ur":
                    st.markdown(f'<div class="urdu">{html.escape(text)}</div>', unsafe_allow_html=True)
                else:
                    typed_key = f"{img_id}|{lang}|{detail}"
                    if st.session_state.get("typed") != typed_key:
                        def typer():
                            for word in text.split(" "):
                                yield word + " "
                                time.sleep(0.02)
                        st.write_stream(typer())
                        st.session_state["typed"] = typed_key
                    else:
                        st.markdown(f'<div class="desc">{html.escape(text)}</div>', unsafe_allow_html=True)

                kb = KB[flower][lang]
                gr = GROW[flower][lang]
                labels = {
                    "en": ("Petals", "Leaves", "Found in", "Season", "Found most in", "Grows best"),
                    "ur": ("پنکھڑیاں", "پتے", "کہاں پایا جاتا ہے", "موسم", "سب سے زیادہ کہاں", "بہترین ماحول"),
                }[lang]
                vals = (kb["petals"], kb["leaves"], kb["habitat"], gr["season"], gr["regions"], gr["tip"])
                facts = "".join(f"<div><dt>{l}</dt><dd>{html.escape(v)}</dd></div>" for l, v in zip(labels, vals))
                direction = ' class="urdu"' if lang == "ur" else ""
                st.markdown(f'<dl class="facts"{direction}>{facts}</dl>', unsafe_allow_html=True)

                st.subheader("Growing calendar" if lang == "en" else "کھلنے کا کیلنڈر")
                grow = GROW[flower]
                cells = "".join(
                    f'<div class="mo {"peak" if m in grow["peak"] else ("also" if m in grow["also"] else "off")}">'
                    f'{MONTHS[m - 1]}</div>' for m in range(1, 13))
                st.markdown(f'<div class="cal" role="img" aria-label="Months when this flower blooms">{cells}</div>',
                            unsafe_allow_html=True)
                st.caption("Gold: main blooming months. Pale: some flowers. Months are for the Northern "
                           "Hemisphere (add about 6 months in the south)." if lang == "en" else
                           "گہرا پیلا: اہم مہینے۔ ہلکا: کچھ پھول۔ مہینے شمالی نصف کرہ کے ہیں۔")

                if use_blip:
                    try:
                        with st.spinner("Writing a neural caption…"):
                            cap = neural_caption(image)
                        st.markdown(f"**Neural caption (BLIP):** {cap}")
                        st.caption("BLIP describes the whole scene. The description above is built from "
                                   "the classifier, the colours in your photo and the flower knowledge base.")
                    except ImportError:
                        st.error("Install the captioning library with `pip install transformers`, then reload.")

                ge = GROW[flower]["en"]
                report = (f"Flower Atlas report\n\nPrediction: {flower} ({conf * 100:.1f}% confidence)\n"
                          f"Top 3: " + ", ".join(f"{c} {p * 100:.1f}%" for c, p in preds) + "\n"
                          f"Colours: " + ", ".join(f"{p['name']} {p['share'] * 100:.0f}%" for p in palette) +
                          f"\nSeason: {ge['season']}; blooms {ge['bloom']}"
                          f"\nFound most in: {ge['regions']}"
                          f"\n\nDescription:\n{text}\n")
                st.download_button("Save description", report, file_name=f"{flower}_report.txt")

# ---------------------------- Performance ----------------------------
@st.cache_data(show_spinner="Evaluating on the test split…")
def evaluate():
    _, _, test_loader = prepare_data()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in test_loader:
            ps += model(x.to(DEVICE)).argmax(1).cpu().tolist()
            ys += y.tolist()
    return np.array(ys), np.array(ps)


with tab_perf:
    st.write("Check how well the model does on images it never saw during training.")
    if st.button("Run evaluation"):
        if not os.path.isdir(DATA_DIR):
            st.error(f"Dataset folder not found at `{DATA_DIR}`.")
        else:
            y, p = evaluate()
            cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
            for a, b in zip(y, p):
                cm[a, b] += 1
            acc = (y == p).mean()
            c1, c2 = st.columns(2)
            c1.metric("Test accuracy", f"{acc * 100:.1f}%")
            c2.metric("Test images", len(y))

            tp = np.diag(cm)
            precision = tp / np.maximum(cm.sum(0), 1)
            recall = tp / np.maximum(cm.sum(1), 1)
            f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
            st.dataframe({
                "Flower": [c.capitalize() for c in CLASSES],
                "Precision": np.round(precision, 3),
                "Recall": np.round(recall, 3),
                "F1": np.round(f1, 3),
                "Images": cm.sum(1),
            }, hide_index=True, use_container_width=True)

            fig, ax = plt.subplots(figsize=(5.2, 4.4))
            ax.imshow(cm, cmap="Greens")
            ax.set_xticks(range(NUM_CLASSES), [c.capitalize() for c in CLASSES], rotation=35, ha="right")
            ax.set_yticks(range(NUM_CLASSES), [c.capitalize() for c in CLASSES])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            for i in range(NUM_CLASSES):
                for j in range(NUM_CLASSES):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            fig.tight_layout()
            st.pyplot(fig)

# ---------------------------- About ----------------------------
with tab_about:
    st.markdown("""
**1. See.** A ResNet18 pretrained on ImageNet and fine-tuned on five flower classes predicts the flower and a confidence score.

**2. Explain.** Grad-CAM highlights the regions of the photo that pushed the model toward its answer.

**3. Measure.** K-means clustering on the photo's pixels finds the main petal colours. Green foliage is filtered out.

**4. Write.** A natural language generation engine plans and realises the description in three steps:
content determination (which facts to say), sentence planning (in what order) and surface realisation (fluent sentences).
Its wording changes with the model's confidence, and it can write in English or Urdu.
It also states the flower's growing season, its main blooming months and where it is found most.

**5. Caption (optional).** BLIP, a pretrained image-to-text transformer, adds a free-form caption of the scene.

Limits: the petal, leaf, season and region details come from the knowledge base for the predicted flower, not from analysing your photo. If the classifier is wrong, the description will be wrong too. Bloom months are for the Northern Hemisphere and vary with local climate.
""")