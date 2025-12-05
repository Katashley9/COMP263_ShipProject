import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0, ResNet50, MobileNetV2, DenseNet121, VGG16
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Create results directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# CSV is here:
TRAIN_CSV = os.path.join(DATA_DIR, "train", "train.csv")

# IMAGES ARE HERE:
IMAGES_DIR = os.path.join(DATA_DIR, "train", "images")

# Model parameters
IMG_HEIGHT = 224  # Standard size for SOTA models
IMG_WIDTH = 224
BATCH_SIZE = 32
SEED = 42
NUM_CLASSES = 5   # 5 ship classes
EPOCHS_SCRATCH = 15
EPOCHS_TRANSFER = 10
EPOCHS_FINETUNE = 5

# Set random seeds for reproducibility
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Class mapping
IDX_TO_NAME = {
    0: "Cargo",
    1: "Military", 
    2: "Carrier",
    3: "Cruise",
    4: "Tankers"
}

# -------------------------------------------------------------------
# 1. LOAD CSV & BUILD PATHS
# -------------------------------------------------------------------
print(">>> Loading train.csv...")
df = pd.read_csv(TRAIN_CSV)
print("DataFrame head:")
print(df.head())

# Create image_path column
df["image_path"] = df["image"].apply(lambda x: os.path.join(IMAGES_DIR, x))

print("\n>>> Checking image paths for first few rows...")
for p in df["image_path"].head(5):
    print(p, "->", os.path.exists(p))

# Convert labels to 0-based indexing
df["category"] = df["category"] - 1

# -------------------------------------------------------------------
# 2. TRAIN / VALIDATION / TEST SPLIT
# -------------------------------------------------------------------
# First split: train+val (80%) and test (20%)
train_val_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    stratify=df["category"]
)

# Second split: train (64%) and val (16%) from train_val_df
train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.2,
    random_state=SEED,
    stratify=train_val_df["category"]
)

print(f"\nTrain size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

# Store paths and labels
train_paths = train_df["image_path"].values
train_labels = train_df["category"].values

val_paths = val_df["image_path"].values
val_labels = val_df["category"].values

test_paths = test_df["image_path"].values
test_labels = test_df["category"].values

# -------------------------------------------------------------------
# 3. DATA PIPELINE FUNCTIONS
# -------------------------------------------------------------------
def preprocess_label(label):
    return tf.cast(label, tf.int32)

def decode_img(path, model_type='efficientnet'):
    """Decode and preprocess image based on model requirements"""
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.cast(img, tf.float32)
    
    # Apply model-specific preprocessing
    if model_type == 'efficientnet':
        img = efficientnet_preprocess(img)
    elif model_type == 'resnet':
        img = resnet_preprocess(img)
    elif model_type == 'mobilenet':
        img = mobilenet_preprocess(img)
    else:
        img = img / 255.0  # Default normalization
    
    return img

def create_dataset(paths, labels, model_type='efficientnet', batch_size=32, shuffle=False, augment=False):
    """Create TensorFlow dataset with optional augmentation"""
    
    def process_example(path, label):
        img = decode_img(path, model_type)
        return img, label
    
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(process_example, num_parallel_calls=tf.data.AUTOTUNE)
    
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=SEED)
    
    if augment:
        def augment_image(img, label):
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, max_delta=0.1)
            img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
            return img, label
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# -------------------------------------------------------------------
# 4. MODEL BUILDING FUNCTIONS
# -------------------------------------------------------------------
def build_model_from_scratch(model_name='EfficientNetB0', input_shape=(224, 224, 3), num_classes=5):
    """Build SOTA model from scratch (random initialization)"""
    print(f"\nBuilding {model_name} from scratch...")
    
    if model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(
            weights=None,  # No pre-trained weights
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'ResNet50':
        base_model = ResNet50(
            weights=None,
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'MobileNetV2':
        base_model = MobileNetV2(
            weights=None,
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'DenseNet121':
        base_model = DenseNet121(
            weights=None,
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'VGG16':
        base_model = VGG16(
            weights=None,
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    else:
        raise ValueError(f"Model {model_name} not supported")
    
    # Add custom classification head
    model = keras.Sequential([
        base_model,
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def build_transfer_model(model_name='EfficientNetB0', input_shape=(224, 224, 3), num_classes=5):
    """Build model with transfer learning (pre-trained weights)"""
    print(f"\nBuilding {model_name} with transfer learning...")
    
    if model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(
            weights='imagenet',  # Pre-trained on ImageNet
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'ResNet50':
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'MobileNetV2':
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'DenseNet121':
        base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    elif model_name == 'VGG16':
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape,
            pooling='avg'
        )
    else:
        raise ValueError(f"Model {model_name} not supported")
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add custom classification head
    model = keras.Sequential([
        base_model,
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model, base_model

def fine_tune_model(model, base_model, unfreeze_layers=20):
    """Unfreeze some layers for fine-tuning"""
    print(f"\nFine-tuning {unfreeze_layers} layers...")
    
    # Unfreeze the top layers of the base model
    base_model.trainable = True
    
    # Freeze all layers except the last 'unfreeze_layers'
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# -------------------------------------------------------------------
# 5. TRAINING AND EVALUATION FUNCTIONS
# -------------------------------------------------------------------
def train_and_evaluate_model(model, train_ds, val_ds, test_ds, model_name, training_type, epochs):
    """Train and evaluate a model"""
    print(f"\n{'='*60}")
    print(f"Training {model_name} - {training_type}")
    print('='*60)
    
    # Compile model
    if training_type != 'fine-tuned':
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    # Train model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-6
            )
        ]
    )
    
    # Evaluate on test set
    print(f"\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Generate predictions
    y_true = []
    y_pred = []
    
    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(predictions, axis=1))
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=list(IDX_TO_NAME.values())))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    return model, history, test_acc, test_loss, cm, y_true, y_pred

def plot_training_history(history, model_name, training_type):
    """Plot training and validation metrics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title(f'{model_name} - {training_type}\nAccuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title(f'{model_name} - {training_type}\nLoss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(RESULTS_DIR, f"{model_name}_{training_type}_history.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    return save_path

def plot_confusion_matrix(cm, model_name, training_type):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=list(IDX_TO_NAME.values()),
                yticklabels=list(IDX_TO_NAME.values()))
    plt.title(f'{model_name} - {training_type}\nConfusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(RESULTS_DIR, f"{model_name}_{training_type}_cm.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    return save_path

def plot_comparison(results_df):
    """Plot comparison between different models and training approaches"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Test Accuracy Comparison
    axes[0, 0].bar(range(len(results_df)), results_df['test_accuracy'])
    axes[0, 0].set_title('Test Accuracy Comparison')
    axes[0, 0].set_xlabel('Model & Training Type')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_xticks(range(len(results_df)))
    axes[0, 0].set_xticklabels(results_df['model_type'], rotation=45, ha='right')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, v in enumerate(results_df['test_accuracy']):
        axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # 2. Test Loss Comparison
    axes[0, 1].bar(range(len(results_df)), results_df['test_loss'])
    axes[0, 1].set_title('Test Loss Comparison')
    axes[0, 1].set_xlabel('Model & Training Type')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_xticks(range(len(results_df)))
    axes[0, 1].set_xticklabels(results_df['model_type'], rotation=45, ha='right')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 3. Training Time Comparison
    if 'training_time' in results_df.columns:
        axes[1, 0].bar(range(len(results_df)), results_df['training_time'])
        axes[1, 0].set_title('Training Time Comparison (seconds)')
        axes[1, 0].set_xlabel('Model & Training Type')
        axes[1, 0].set_ylabel('Time (s)')
        axes[1, 0].set_xticks(range(len(results_df)))
        axes[1, 0].set_xticklabels(results_df['model_type'], rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4. Parameters Count Comparison
    if 'num_params' in results_df.columns:
        axes[1, 1].bar(range(len(results_df)), results_df['num_params'])
        axes[1, 1].set_title('Number of Parameters Comparison')
        axes[1, 1].set_xlabel('Model & Training Type')
        axes[1, 1].set_ylabel('Parameters (millions)')
        axes[1, 1].set_xticks(range(len(results_df)))
        axes[1, 1].set_xticklabels(results_df['model_type'], rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(RESULTS_DIR, "sota_comparison_summary.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    return save_path

# -------------------------------------------------------------------
# 6. MAIN EXPERIMENT: STATE-OF-THE-ART MODELS
# -------------------------------------------------------------------
def run_sota_experiment():
    """Main function to run Experiment 3: State-of-the-Art Models"""
    print("\n" + "="*80)
    print("EXPERIMENT 3: STATE-OF-THE-ART MODELS COMPARISON")
    print("="*80)
    
    # Define models to experiment with
    models_to_test = ['EfficientNetB0', 'ResNet50', 'MobileNetV2']
    
    # Store results
    all_results = []
    
    for model_name in models_to_test:
        print(f"\n{'#'*80}")
        print(f"EXPERIMENTING WITH: {model_name}")
        print(f"{'#'*80}")
        
        # Get model-specific preprocessing
        model_type = 'efficientnet' if 'EfficientNet' in model_name else \
                    'resnet' if 'ResNet' in model_name else \
                    'mobilenet' if 'MobileNet' in model_name else 'default'
        
        # Create datasets for this model
        train_ds = create_dataset(train_paths, train_labels, model_type, BATCH_SIZE, shuffle=True, augment=True)
        val_ds = create_dataset(val_paths, val_labels, model_type, BATCH_SIZE, shuffle=False, augment=False)
        test_ds = create_dataset(test_paths, test_labels, model_type, BATCH_SIZE, shuffle=False, augment=False)
        
        # -----------------------------------------------------------------
        # A. TRAIN FROM SCRATCH
        # -----------------------------------------------------------------
        print(f"\n{'='*60}")
        print(f"A. TRAINING {model_name} FROM SCRATCH")
        print('='*60)
        
        scratch_model = build_model_from_scratch(model_name)
        scratch_model.summary()
        
        # Train and evaluate
        start_time = tf.timestamp()
        scratch_model, scratch_history, scratch_acc, scratch_loss, scratch_cm, _, _ = train_and_evaluate_model(
            scratch_model, train_ds, val_ds, test_ds, model_name, 'From Scratch', EPOCHS_SCRATCH
        )
        training_time = tf.timestamp() - start_time
        
        # Plot results
        plot_training_history(scratch_history, model_name, 'From Scratch')
        plot_confusion_matrix(scratch_cm, model_name, 'From Scratch')
        
        # Store scratch results
        all_results.append({
            'model_name': model_name,
            'model_type': f'{model_name}_Scratch',
            'training_type': 'From Scratch',
            'test_accuracy': scratch_acc,
            'test_loss': scratch_loss,
            'training_time': float(training_time),
            'num_params': scratch_model.count_params() / 1e6,  # in millions
            'history': scratch_history,
            'model': scratch_model
        })
        
        # -----------------------------------------------------------------
        # B. TRANSFER LEARNING
        # -----------------------------------------------------------------
        print(f"\n{'='*60}")
        print(f"B. TRANSFER LEARNING WITH {model_name}")
        print('='*60)
        
        transfer_model, base_model = build_transfer_model(model_name)
        transfer_model.summary()
        
        # Train and evaluate
        start_time = tf.timestamp()
        transfer_model, transfer_history, transfer_acc, transfer_loss, transfer_cm, _, _ = train_and_evaluate_model(
            transfer_model, train_ds, val_ds, test_ds, model_name, 'Transfer Learning', EPOCHS_TRANSFER
        )
        training_time = tf.timestamp() - start_time
        
        # Plot results
        plot_training_history(transfer_history, model_name, 'Transfer Learning')
        plot_confusion_matrix(transfer_cm, model_name, 'Transfer Learning')
        
        # Store transfer learning results
        all_results.append({
            'model_name': model_name,
            'model_type': f'{model_name}_Transfer',
            'training_type': 'Transfer Learning',
            'test_accuracy': transfer_acc,
            'test_loss': transfer_loss,
            'training_time': float(training_time),
            'num_params': transfer_model.count_params() / 1e6,  # in millions
            'history': transfer_history,
            'model': transfer_model
        })
        
        # -----------------------------------------------------------------
        # C. FINE-TUNING
        # -----------------------------------------------------------------
        print(f"\n{'='*60}")
        print(f"C. FINE-TUNING {model_name}")
        print('='*60)
        
        # Fine-tune the transfer model
        fine_tuned_model = fine_tune_model(transfer_model, base_model, unfreeze_layers=20)
        
        # Train and evaluate
        start_time = tf.timestamp()
        fine_tuned_model, fine_history, fine_acc, fine_loss, fine_cm, _, _ = train_and_evaluate_model(
            fine_tuned_model, train_ds, val_ds, test_ds, model_name, 'Fine-tuned', EPOCHS_FINETUNE
        )
        training_time = tf.timestamp() - start_time
        
        # Plot results
        plot_training_history(fine_history, model_name, 'Fine-tuned')
        plot_confusion_matrix(fine_cm, model_name, 'Fine-tuned')
        
        # Store fine-tuning results
        all_results.append({
            'model_name': model_name,
            'model_type': f'{model_name}_FineTuned',
            'training_type': 'Fine-tuned',
            'test_accuracy': fine_acc,
            'test_loss': fine_loss,
            'training_time': float(training_time),
            'num_params': fine_tuned_model.count_params() / 1e6,  # in millions
            'history': fine_history,
            'model': fine_tuned_model
        })
    
    # -----------------------------------------------------------------
    # 7. COMPARATIVE ANALYSIS
    # -----------------------------------------------------------------
    print("\n" + "="*80)
    print("COMPARATIVE ANALYSIS OF ALL MODELS")
    print("="*80)
    
    # Create results DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Display results table
    print("\n" + "="*80)
    print("SUMMARY OF RESULTS")
    print("="*80)
    print(results_df[['model_type', 'training_type', 'test_accuracy', 'test_loss', 'training_time', 'num_params']].to_string())
    
    # Save results to CSV
    results_csv_path = os.path.join(RESULTS_DIR, "sota_results_summary.csv")
    results_df.to_csv(results_csv_path, index=False)
    print(f"\nResults saved to: {results_csv_path}")
    
    # Plot comprehensive comparison
    plot_comparison(results_df)
    
    # Print conclusions
    print("\n" + "="*80)
    print("KEY FINDINGS & CONCLUSIONS")
    print("="*80)
    
    # Find best model
    best_model_idx = results_df['test_accuracy'].idxmax()
    best_model = results_df.loc[best_model_idx]
    
    print(f"\n1. BEST PERFORMING MODEL:")
    print(f"   Model: {best_model['model_type']}")
    print(f"   Test Accuracy: {best_model['test_accuracy']:.4f}")
    print(f"   Test Loss: {best_model['test_loss']:.4f}")
    
    print(f"\n2. TRANSFER LEARNING VS FROM SCRATCH:")
    for model_name in models_to_test:
        scratch_acc = results_df[(results_df['model_name'] == model_name) & 
                                (results_df['training_type'] == 'From Scratch')]['test_accuracy'].values[0]
        transfer_acc = results_df[(results_df['model_name'] == model_name) & 
                                 (results_df['training_type'] == 'Transfer Learning')]['test_accuracy'].values[0]
        improvement = ((transfer_acc - scratch_acc) / scratch_acc) * 100
        print(f"   {model_name}: Transfer learning improves accuracy by {improvement:+.1f}%")
    
    print(f"\n3. FINE-TUNING IMPROVEMENT:")
    for model_name in models_to_test:
        transfer_acc = results_df[(results_df['model_name'] == model_name) & 
                                 (results_df['training_type'] == 'Transfer Learning')]['test_accuracy'].values[0]
        fine_acc = results_df[(results_df['model_name'] == model_name) & 
                             (results_df['training_type'] == 'Fine-tuned')]['test_accuracy'].values[0]
        improvement = ((fine_acc - transfer_acc) / transfer_acc) * 100
        print(f"   {model_name}: Fine-tuning improves over transfer learning by {improvement:+.1f}%")
    
    print(f"\n4. COMPUTATIONAL EFFICIENCY:")
    for model_name in models_to_test:
        scratch_time = results_df[(results_df['model_name'] == model_name) & 
                                 (results_df['training_type'] == 'From Scratch')]['training_time'].values[0]
        transfer_time = results_df[(results_df['model_name'] == model_name) & 
                                  (results_df['training_type'] == 'Transfer Learning')]['training_time'].values[0]
        time_saving = ((scratch_time - transfer_time) / scratch_time) * 100
        print(f"   {model_name}: Transfer learning saves {time_saving:.1f}% training time")
    
    return results_df, all_results

# -------------------------------------------------------------------
# 8. SAMPLE IMAGES VISUALIZATION
# -------------------------------------------------------------------
def visualize_sample_images():
    """Display sample images from each class"""
    print("\n>>> Displaying sample images from each class...")
    
    # Get one sample from each class
    samples = []
    for class_idx in range(NUM_CLASSES):
        class_samples = df[df['category'] == class_idx].head(1)
        if len(class_samples) > 0:
            samples.append(class_samples.iloc[0])
    
    # Display samples
    plt.figure(figsize=(15, 3))
    for i, sample in enumerate(samples):
        img_path = sample['image_path']
        img = tf.io.read_file(img_path)
        img = tf.io.decode_image(img, channels=3)
        img = tf.image.resize(img, [150, 150])
        img = img / 255.0
        
        ax = plt.subplot(1, NUM_CLASSES, i + 1)
        plt.imshow(img)
        plt.title(f"{IDX_TO_NAME[sample['category']]}\nClass {sample['category']}")
        plt.axis('off')
    
    plt.tight_layout()
    
    # Save sample images
    save_path = os.path.join(RESULTS_DIR, "sample_images.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Sample images saved to: {save_path}")

# -------------------------------------------------------------------
# 9. MAIN EXECUTION
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*80)
    print("COMP 263 TERM PROJECT - EXPERIMENT 3: STATE-OF-THE-ART MODELS")
    print("="*80)
    
    # Visualize sample images
    visualize_sample_images()
    
    # Run the main experiment
    results_df, all_results = run_sota_experiment()
    
    # Save all models
    print("\n>>> Saving trained models...")
    for result in all_results:
        model_save_path = os.path.join(RESULTS_DIR, f"{result['model_type'].replace(' ', '_')}.h5")
        result['model'].save(model_save_path)
        print(f"Saved: {model_save_path}")
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nAll results have been saved to the 'results' folder.")
    print("This includes:")
    print("  - Training history plots for each model and training type")
    print("  - Confusion matrices for each experiment")
    print("  - Comparative analysis plots")
    print("  - CSV file with all numerical results")
    print("  - Saved model files (.h5 format)")
    print("\nThese results can be used for your analysis report and presentation.")