import os
import random
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train", "train.csv")
IMAGES_DIR = os.path.join(DATA_DIR, "train", "images")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "experiment2")
os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
SEED = 42
NUM_CLASSES = 5
EPOCHS = 10

tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# -------------------------------------------------------------------
# 1. LOAD CSV & BUILD PATHS
# -------------------------------------------------------------------
print(">>> Loading train.csv...")
df = pd.read_csv(TRAIN_CSV)
df["image_path"] = df["image"].apply(lambda x: os.path.join(IMAGES_DIR, x))

print(f"Total samples: {len(df)}")
print(df["category"].value_counts())

# -------------------------------------------------------------------
# 2. TRAIN / VALIDATION SPLIT (STRATIFIED)
# -------------------------------------------------------------------
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    stratify=df["category"]
)

print(f"\nTrain size: {len(train_df)}, Val size: {len(val_df)}")

train_paths = train_df["image_path"].values
train_labels = train_df["category"].values
val_paths = val_df["image_path"].values
val_labels = val_df["category"].values

# -------------------------------------------------------------------
# 3. TF.DATA PIPELINE
# -------------------------------------------------------------------
def decode_img(path):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.cast(img, tf.float32) / 255.0
    return img

def preprocess_label(label):
    return label - 1

def process_example(path, label):
    img = decode_img(path)
    label = preprocess_label(label)
    return img, label

def make_dataset(paths, labels, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(process_example, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=SEED)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

print("\n>>> Building tf.data datasets...")
train_ds = make_dataset(train_paths, train_labels, shuffle=True)
val_ds = make_dataset(val_paths, val_labels, shuffle=False)

# -------------------------------------------------------------------
# 4. TRANSFER LEARNING MODEL BUILDERS
# -------------------------------------------------------------------

def build_mobilenet_transfer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), 
                             num_classes=NUM_CLASSES, 
                             freeze_base=True):
    """MobileNet with transfer learning"""
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    if freeze_base:
        base_model.trainable = False
    
    inputs = keras.Input(shape=input_shape)
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs, name="mobilenet_transfer")
    return model

def build_resnet50_transfer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), 
                            num_classes=NUM_CLASSES, 
                            freeze_base=True):
    """ResNet50 with transfer learning"""
    base_model = keras.applications.ResNet50(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    if freeze_base:
        base_model.trainable = False
    
    inputs = keras.Input(shape=input_shape)
    x = keras.applications.resnet50.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs, name="resnet50_transfer")
    return model

def build_efficientnet_transfer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), 
                                num_classes=NUM_CLASSES, 
                                freeze_base=True):
    """EfficientNetB0 with transfer learning"""
    base_model = keras.applications.EfficientNetB0(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    if freeze_base:
        base_model.trainable = False
    
    inputs = keras.Input(shape=input_shape)
    x = keras.applications.efficientnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs, name="efficientnet_transfer")
    return model

def build_vgg16_transfer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), 
                         num_classes=NUM_CLASSES, 
                         freeze_base=True):
    """VGG16 with transfer learning"""
    base_model = keras.applications.VGG16(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    if freeze_base:
        base_model.trainable = False
    
    inputs = keras.Input(shape=input_shape)
    x = keras.applications.vgg16.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs, name="vgg16_transfer")
    return model

def build_inceptionv3_transfer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), 
                               num_classes=NUM_CLASSES, 
                               freeze_base=True):
    """InceptionV3 with transfer learning"""
    base_model = keras.applications.InceptionV3(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    if freeze_base:
        base_model.trainable = False
    
    inputs = keras.Input(shape=input_shape)
    x = keras.applications.inception_v3.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs, name="inceptionv3_transfer")
    return model

# -------------------------------------------------------------------
# 5. EXPERIMENT CONFIGS
# -------------------------------------------------------------------

experiments = {
    "MobileNetV2_Frozen": {
        "builder": build_mobilenet_transfer,
        "params": {"freeze_base": True},
        "learning_rate": 1e-3,
        "description": "MobileNetV2 - Frozen base layers (feature extraction)"
    },
    "MobileNetV2_Unfrozen": {
        "builder": build_mobilenet_transfer,
        "params": {"freeze_base": False},
        "learning_rate": 1e-5,
        "description": "MobileNetV2 - Fine-tuning all layers"
    },
    "ResNet50_Frozen": {
        "builder": build_resnet50_transfer,
        "params": {"freeze_base": True},
        "learning_rate": 1e-3,
        "description": "ResNet50 - Frozen base layers (feature extraction)"
    },
    "ResNet50_Unfrozen": {
        "builder": build_resnet50_transfer,
        "params": {"freeze_base": False},
        "learning_rate": 1e-5,
        "description": "ResNet50 - Fine-tuning all layers"
    },
    "EfficientNetB0_Frozen": {
        "builder": build_efficientnet_transfer,
        "params": {"freeze_base": True},
        "learning_rate": 1e-3,
        "description": "EfficientNetB0 - Frozen base layers (feature extraction)"
    },
    "EfficientNetB0_Unfrozen": {
        "builder": build_efficientnet_transfer,
        "params": {"freeze_base": False},
        "learning_rate": 1e-5,
        "description": "EfficientNetB0 - Fine-tuning all layers"
    },
}

# -------------------------------------------------------------------
# 6. TRAIN FUNCTION
# -------------------------------------------------------------------

def train_model(model_name, config, train_ds, val_ds, epochs=EPOCHS):
    """Train a single transfer learning model"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"Description: {config['description']}")
    print(f"{'='*60}")
    
    model = config["builder"](**config["params"])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )
    
    print(model.summary())
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1
    )
    
    return model, history

# -------------------------------------------------------------------
# 7. RUN ALL EXPERIMENTS
# -------------------------------------------------------------------

results_df_data = []
all_histories = {}
all_models = {}

for model_name, config in experiments.items():
    model, history = train_model(model_name, config, train_ds, val_ds, epochs=EPOCHS)
    all_models[model_name] = model
    all_histories[model_name] = history
    
    # Extract final metrics
    final_train_acc = history.history["accuracy"][-1]
    final_val_acc = history.history["val_accuracy"][-1]
    final_train_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]
    
    results_df_data.append({
        "Model": model_name,
        "Description": config["description"],
        "Final Train Acc": final_train_acc,
        "Final Val Acc": final_val_acc,
        "Final Train Loss": final_train_loss,
        "Final Val Loss": final_val_loss,
        "Overfitting Gap": final_train_acc - final_val_acc,
    })

results_df = pd.DataFrame(results_df_data)
print("\n" + "="*80)
print("EXPERIMENT 2 SUMMARY - TRANSFER LEARNING")
print("="*80)
print(results_df.to_string(index=False))

# Save results
results_csv_path = os.path.join(RESULTS_DIR, "experiment2_results.csv")
results_df.to_csv(results_csv_path, index=False)
print(f"\nResults saved to: {results_csv_path}")

# -------------------------------------------------------------------
# 8. VISUALIZATION - COMPARE ALL MODELS
# -------------------------------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Experiment 2: Transfer Learning Comparison", fontsize=16, fontweight="bold")

for idx, (model_name, history) in enumerate(all_histories.items()):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]
    
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    epochs_range = range(1, len(acc) + 1)
    
    ax.plot(epochs_range, acc, label="Train Acc", marker='o', markersize=4)
    ax.plot(epochs_range, val_acc, label="Val Acc", marker='s', markersize=4)
    ax.set_title(model_name, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(RESULTS_DIR, "all_models_accuracy.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"Plot saved to: {plot_path}")
plt.show()

# -------------------------------------------------------------------
# 9. COMPARISON METRICS PLOT
# -------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

models = results_df["Model"].values
train_accs = results_df["Final Train Acc"].values
val_accs = results_df["Final Val Acc"].values

x = np.arange(len(models))
width = 0.35

axes[0].bar(x - width/2, train_accs, width, label="Train Acc", alpha=0.8)
axes[0].bar(x + width/2, val_accs, width, label="Val Acc", alpha=0.8)
axes[0].set_xlabel("Model")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Final Accuracy Comparison")
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, rotation=45, ha="right")
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis="y")

overfitting_gaps = results_df["Overfitting Gap"].values
axes[1].bar(models, overfitting_gaps, alpha=0.8, color="orange")
axes[1].set_xlabel("Model")
axes[1].set_ylabel("Overfitting Gap (Train Acc - Val Acc)")
axes[1].set_title("Overfitting Analysis")
axes[1].set_xticklabels(models, rotation=45, ha="right")
axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
metrics_plot_path = os.path.join(RESULTS_DIR, "metrics_comparison.png")
plt.savefig(metrics_plot_path, dpi=150, bbox_inches="tight")
print(f"Metrics plot saved to: {metrics_plot_path}")
plt.show()

# -------------------------------------------------------------------
# 10. FROZEN vs UNFROZEN COMPARISON
# -------------------------------------------------------------------

frozen_models = [m for m in results_df["Model"].values if "Frozen" in m]
unfrozen_models = [m for m in results_df["Model"].values if "Unfrozen" in m]

frozen_accs = results_df[results_df["Model"].isin(frozen_models)]["Final Val Acc"].values
unfrozen_accs = results_df[results_df["Model"].isin(unfrozen_models)]["Final Val Acc"].values

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(frozen_models))
width = 0.35

ax.bar(x - width/2, frozen_accs, width, label="Frozen (Feature Extraction)", alpha=0.8, color="skyblue")
ax.bar(x + width/2, unfrozen_accs, width, label="Unfrozen (Fine-tuning)", alpha=0.8, color="orange")

ax.set_xlabel("Base Model")
ax.set_ylabel("Validation Accuracy")
ax.set_title("Transfer Learning: Frozen vs Fine-tuning")
ax.set_xticks(x)
ax.set_xticklabels([m.split("_")[0] for m in frozen_models])
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
comparison_plot_path = os.path.join(RESULTS_DIR, "frozen_vs_unfrozen.png")
plt.savefig(comparison_plot_path, dpi=150, bbox_inches="tight")
print(f"Frozen vs Unfrozen plot saved to: {comparison_plot_path}")
plt.show()

# -------------------------------------------------------------------
# 11. ANALYSIS & CONCLUSIONS
# -------------------------------------------------------------------

best_model_idx = results_df["Final Val Acc"].idxmax()
best_model = results_df.loc[best_model_idx]

print("\n" + "="*80)
print("KEY FINDINGS")
print("="*80)
print(f"\nBest Model: {best_model['Model']}")
print(f"Description: {best_model['Description']}")
print(f"Validation Accuracy: {best_model['Final Val Acc']:.4f}")
print(f"Overfitting Gap: {best_model['Overfitting Gap']:.4f}")

# Save analysis
analysis_text = f"""
EXPERIMENT 2: TRANSFER LEARNING FOR FEATURE EXTRACTION
=======================================================

OBJECTIVE:
Test transfer learning using pre-trained ImageNet models to extract features
for ship image classification. Compare frozen (feature extraction) vs unfrozen
(fine-tuning) approaches.

MODELS TESTED:
{results_df.to_string(index=False)}

BEST PERFORMING MODEL: {best_model['Model']}
- Description: {best_model['Description']}
- Final Validation Accuracy: {best_model['Final Val Acc']:.4f}
- Final Training Accuracy: {best_model['Final Train Acc']:.4f}
- Overfitting Gap (Train - Val): {best_model['Overfitting Gap']:.4f}

KEY INSIGHTS:

1. FROZEN vs FINE-TUNING:
   - Frozen models: Use pre-trained features without modification (faster training)
   - Unfrozen models: Allow fine-tuning of all layers (better adaptation to domain)
   
2. BASE MODEL COMPARISON:
   - MobileNetV2: Lightweight, fast, lower memory footprint
   - ResNet50: Strong feature extraction, good accuracy
   - EfficientNetB0: Efficient accuracy/latency trade-off

3. TRANSFER LEARNING ADVANTAGE:
   - Pre-trained models converge faster than training from scratch
   - ImageNet features transfer well to ship classification
   - Reduces training time significantly

RECOMMENDATIONS:
- Use {best_model['Model']} for ship classification task
- Consider {best_model['Model'].split('_')[0]} as base architecture
- Fine-tuning strategy: Frozen approach for quick results, unfrozen for best accuracy
- Combine with Experiment 1 custom CNN for ensemble methods
"""

analysis_path = os.path.join(RESULTS_DIR, "analysis.txt")
with open(analysis_path, "w") as f:
    f.write(analysis_text)

print(f"\nAnalysis saved to: {analysis_path}")
print("\n>>> Experiment 2 Complete!")