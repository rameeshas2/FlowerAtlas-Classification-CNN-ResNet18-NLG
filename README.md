<div align="center">

# 🌸 Flower Atlas

### Explainable flower recognition that *talks back*

A CNN names the flower · Grad-CAM shows where it looked · k-means finds the colours · an NLG engine writes the description in **English** and **اردو**

![Python](https://img.shields.io/badge/Python-3.9%2B-3F6B4B?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-NLG-E6A2B8?style=flat-square)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-Grad--CAM-7B2C5A?style=flat-square)

<br>

<img width="800" height="397" alt="image" src="https://github.com/user-attachments/assets/a1695012-f0c5-40d8-b968-facfab0c50fd" />


<!-- Optional: record a 10-second screen capture and save it as screenshots/demo.gif, then uncomment:
<br><br>
<img src="screenshots/demo.gif" alt="Flower Atlas demo" width="700">
-->

</div>

<br>

## ✨ What does it do?

Most flower classifiers say *"rose 94%"* and stop. Flower Atlas also tells you **why**, and **what the flower looks like**.

You upload a photo. You get:

> 🌻 **Sunflower** · 96% confident
>
> *This photo clearly shows a sunflower. Its dominant colours are yellow and brown, and the bloom has large bright-yellow petals surrounding a big dark brown centre. Its foliage typically consists of broad, heart-shaped, rough green leaves on a tall, thick stem. It is commonly found in open, sunny fields and farms. Its main season is summer, and it blooms mostly from July to September. It is found most in North America, where it is native, and grown as a crop in Ukraine, Russia, Argentina and China. Young sunflowers follow the sun across the sky, a behaviour called heliotropism.*

<sub>Example output. The wording changes with the photo and the model's confidence.</sub>

<br>

## 🌼 Features

| | Feature | Details |
|---|---|---|
| 🔍 | **Flower recognition** | 5 classes (daisy, dandelion, rose, sunflower, tulip) using ResNet18 transfer learning |
| 🔥 | **Explainability** | Grad-CAM heatmap of the regions that drove the prediction |
| 🎨 | **Colour analysis** | Dominant petal colours from the photo's pixels (k-means, green foliage removed) |
| 🌱 | **Growing season** | Season, main blooming months (with a 12-month calendar) and where each flower is found most |
| 📝 | **NLG descriptions** | Knowledge base + rule-based generation, brief or detailed |
| 🌍 | **English and Urdu** | Separate Urdu templates, not machine-translated |
| 🎚️ | **Confidence-aware wording** | "clearly shows" (90%+), "most likely" (60-90%), "not very sure" (below 60%) plus the runner-up flower |
| 🤖 | **Neural caption (optional)** | BLIP image-to-text transformer, for comparison with the rule-based text |
| 🛡️ | **Flower checker** | CLIP zero-shot check that rejects non-flower photos (switch it off in the sidebar if you like) |
| 📷 | **Easy input** | Upload or camera, top-3 confidence bars, downloadable report |
| 📊 | **Performance tab** | Accuracy, per-class precision, recall, F1 and a confusion matrix |

<br>

## 🖼️ Gallery

<table>
  <tr>
    <td align="center"><img width="500" height="246" alt="image" src="https://github.com/user-attachments/assets/be253761-3142-4472-ab3c-ef58a140fe4b" />
<br><sub><b>Grad-CAM</b><br>where the model looked</sub></td>
    <td align="center"><img width="500" height="246" alt="image" src="https://github.com/user-attachments/assets/f33e24b8-e18a-4029-93cb-42c22bf0b50c" />
<br><sub><b>Colour palette</b><br>measured from the pixels</sub></td>
    <td align="center"><img width="500" height="246" alt="image" src="https://github.com/user-attachments/assets/f212e79c-d51e-425f-9551-9023c4f2ad91" />
<br><sub><b>Urdu mode</b><br>written, not translated</sub></td>
  </tr>
  <tr>
    <td align="center"><img width="500" height="246" alt="image" src="https://github.com/user-attachments/assets/67742fb8-d092-47f1-b2b1-5bf19b283e43" />
<br><sub><b>English description</b><br>detailed mode</sub></td>
    <td align="center"><img width="500" height="246" alt="image" src="https://github.com/user-attachments/assets/f1f62bae-49fd-4db9-88c1-3141e6bb8c63" />
<br><sub><b>Start screen</b><br>settings in the sidebar</sub></td>
    <td align="center"><img width="500" height="246" alt="image" src="https://github.com/user-attachments/assets/def6613e-2536-4267-9b1b-ddcab013cba1" /><br>
      <img width="258" height="243" alt="image" src="https://github.com/user-attachments/assets/294db35e-c038-406e-a8b5-e15bc44fa813" />

><br><sub><b>Model performance</b><br>metrics and confusion matrix</sub></td>
  </tr>
</table>

<br>

## 🧠 How it works

```mermaid
flowchart LR
    A[📷 Photo] --> B[🛡️ Flower checker<br/>CLIP]
    B --> C[🧠 ResNet18<br/>class + confidence]
    C --> D[🔥 Grad-CAM<br/>heatmap]
    A --> E[🎨 k-means<br/>colour palette]
    C --> F[📝 NLG engine<br/>+ knowledge base]
    E --> F
    F --> G[🌍 English / Urdu<br/>description]
```

**The NLG part follows the classic three stages** (Reiter & Dale, 2000):

| Stage | What happens | Example |
|---|---|---|
| 1. Content determination | Choose which facts to say | class, confidence, colours, petals, leaves, habitat, season, regions, one fun fact |
| 2. Sentence planning | Order the facts, pick wording variants | opener first, then appearance, then leaves |
| 3. Surface realisation | Turn them into fluent sentences | *"This most likely shows a rose."* |

> [!TIP]
> Templates are used on purpose. They **cannot invent false facts**, work offline and are easy to control. The optional BLIP caption shows the neural alternative.

<br>

## 📚 Dataset and training

**Data:** [Flowers Recognition on Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition), **4,317 images**.

| 🌼 Daisy | 🌿 Dandelion | 🌹 Rose | 🌻 Sunflower | 🌷 Tulip |
|:---:|:---:|:---:|:---:|:---:|
| 764 | 1,052 | 784 | 733 | 984 |

Split (seed 42): **3,453 train · 431 validation · 433 test** (about 80 / 10 / 10).

<div align="center">
<img src="screenshots/05_class_counts.png" alt="Images per class" width="520">
</div>

<details>
<summary><b>Model and training details</b></summary>

<br>

- **ResNet18** pretrained on ImageNet, final layer replaced by 5 outputs, all layers fine-tuned
- Input 224 x 224, ImageNet normalisation
- Augmentation (training only): horizontal flip, rotation up to 20 degrees, colour jitter
- AdamW, learning rate 3e-4, weight decay 1e-4, batch size 32, up to 20 epochs
- Early stopping (patience 5). The best validation-loss weights are saved to `flower_resnet18.pth`

</details>

<br>

## 📈 Results

<!-- TODO: replace XX.X with the accuracy shown in the app's "Model performance" tab -->
<div align="center">

### Test accuracy: **86.6%**
<sub>on 433 unseen test images</sub>

</div>

<br>

## 🚀 Quick start

```powershell
# 1. Clone
git clone https://github.com/rameeshas2/FlowerAtlas-Classification-CNN-ResNet18-NLG.git
cd FlowerAtlas-Classification-CNN-ResNet18-NLG

# 2. Install
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 3. Run
python -m streamlit run flower_atlas.py
```

Then open <kbd>http://localhost:8501</kbd> and drop in a flower photo. 🌸

> [!NOTE]
> The first time the flower checker runs, it downloads the CLIP model (about 600 MB). After that it starts quickly. You can switch the checker off in the sidebar.

<details>
<summary><b>Dataset and model file</b></summary>

<br>

- **Model:** if `flower_resnet18.pth` is in the folder, it loads instantly. If not, the app trains on first launch (a progress bar is shown, slow on a CPU).
- **Dataset:** only needed for training and the Model performance tab. Download it from [Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) and extract it so `daisy`, `dandelion`, `rose`, `sunflower` and `tulip` sit inside `data/flowers/`.
- **Image counts:** `python class_counts.py` prints the counts and saves the chart.

</details>

<br>

## 🗂️ Project structure

```
.
├── flower_atlas.py            # Streamlit app (classifier, Grad-CAM, NLG, CLIP flower checker)
├── class_counts.py            # Counts images per class and draws the chart
├── flower_resnet18.pth        # Trained model weights
├── requirements.txt
├── .streamlit/config.toml     # Theme and server settings
├── screenshots/               # Images used in this README
└── data/flowers/              # Dataset
```

<br>

## ⚠️ Known limitations

> [!WARNING]
> **The classifier is closed-set.** It has only 5 outputs, so it must pick a flower even for a photo of something else. For example, a portrait was once labelled "Rose" at about 66%.

<div align="center">
<img width="500" height="230" alt="image" src="https://github.com/user-attachments/assets/c9985501-c2d0-44ac-8b42-a6cd04e872bf" />

&nbsp;&nbsp;➜&nbsp;&nbsp;
<img width="500" height="230" alt="image" src="https://github.com/user-attachments/assets/dccf9d50-96df-4748-8727-442bba729ffe" />

<br>
<sub><b>Left:</b> a portrait forced into a flower class. <b>Right:</b> the CLIP checker rejects it.</sub>
</div>

<br>

- The petal, leaf, season and region sentences come from a **knowledge base** for the predicted class. They are not detected in the photo, so a wrong prediction gives a wrong description.
- Bloom months are for the **Northern Hemisphere** and vary with local climate.
- Only 5 species. Colour naming uses simple HSV rules and can be affected by lighting.
- The Urdu text should be reviewed by a native speaker.

## 🔮 Future work

- [ ] More species (for example Oxford 102 Flowers)
- [ ] A sixth "not a flower" class trained on non-flower images
- [ ] A captioning model fine-tuned on flower captions
- [ ] Leaf and petal detection with segmentation
- [ ] Caption evaluation with BLEU and ROUGE
- [ ] A mobile app

<br>

## ❓ FAQ

<details>
<summary><b>Why a template NLG engine and not a large language model?</b></summary>

<br>

Templates are predictable and fact-checked, work offline and cost nothing. A neural model could write richer text but might state a wrong detail with confidence. The optional BLIP caption lets you compare both approaches.

</details>

<details>
<summary><b>Why ResNet18?</b></summary>

<br>

It is small and fast enough for a CPU, accurate on flowers after fine-tuning, and its skip connections make training stable.

</details>

<details>
<summary><b>What does the heatmap mean?</b></summary>

<br>

Grad-CAM weights the last convolutional feature maps by the gradient of the predicted class score. Bright areas pushed the model toward its answer. For a sunflower it should light up the petals and centre.

</details>

<details>
<summary><b>Where do the colours come from?</b></summary>

<br>

From the photo itself. The app takes the central part of the image, removes green pixels, groups the rest with k-means (k = 4) and names each cluster centre with simple HSV rules.

</details>

<br>

## 📖 References

<details>
<summary><b>Show references</b></summary>

<br>

- Nilsback & Zisserman (2008). Automated flower classification over a large number of classes. *ICVGIP*.
- He et al. (2016). Deep residual learning for image recognition. *CVPR*.
- Selvaraju et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV*.
- Reiter & Dale (2000). *Building Natural Language Generation Systems*. Cambridge University Press.
- Li et al. (2022). BLIP: bootstrapping language-image pre-training. *ICML*.
- Radford et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*.

</details>

<br>

<div align="center">

## 💗 Author

**Rameesha Shahid** · University of Lahore · 8th semester

[![GitHub](https://img.shields.io/badge/GitHub-rameeshas2-181717?style=flat-square&logo=github)](https://github.com/rameeshas2)
[![Portfolio](https://img.shields.io/badge/Portfolio-rameeshas2.github.io-cfa25e?style=flat-square)](https://rameeshas2.github.io)

<sub>Code under the [MIT License](LICENSE). The dataset belongs to its original authors on Kaggle; please follow its terms.</sub>

<br>


</div>
