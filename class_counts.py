import os
import matplotlib.pyplot as plt

root = "data/flowers"
os.makedirs("screenshots", exist_ok=True)
names = sorted(os.listdir(root))
counts = [len([f for f in os.listdir(os.path.join(root, n))
               if f.lower().endswith((".jpg", ".jpeg", ".png"))]) for n in names]
total = sum(counts)
print(dict(zip(names, counts)), "TOTAL:", total)
print("train", int(0.8 * total), "val", int(0.1 * total),
      "test", total - int(0.8 * total) - int(0.1 * total))

plt.figure(figsize=(7, 4))
bars = plt.bar([n.capitalize() for n in names], counts, color="#3F6B4B")
plt.bar_label(bars)
plt.ylabel("Number of images")
plt.title("Images per class")
plt.tight_layout()
plt.savefig("screenshots/05_class_counts.png", dpi=200)