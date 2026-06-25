"""
Sonar Image Enhancement — Attention Residual U-Net
===================================================
Usage
-----
TRAIN (default):
    python ProjectIV.py

DENOISE all noise images → cleaner/:
    python ProjectIV.py --mode denoise

REFINE cleaner/ → cleanest/:
    python ProjectIV.py --mode refine

INFERENCE on new images (no retraining):
    python ProjectIV.py --mode infer ^
        --model sonar_unet_enhanced.h5 ^
        --input path/to/image_or_folder ^
        --output_dir inferred_outputs

EVALUATE a saved model on the test split:
    python ProjectIV.py --mode eval ^
        --model sonar_unet_enhanced.h5
"""

import os
import sys
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv2D, Input, concatenate, MaxPooling2D,
    UpSampling2D, BatchNormalization, Dropout,
    Activation, Multiply, Add
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam

# ─────────────────────────── CONFIG ────────────────────────────────────────
IMG_SIZE         = 128
IMG_CHANNELS     = 3
BATCH_SIZE       = 8
EPOCHS           = 100
LEARNING_RATE    = 1e-4
VALIDATION_SPLIT = 0.2
RANDOM_SEED      = 42

# Place your noisy (input) images in the Noise folder and their corresponding
# clean (ground truth) images with identical filenames in the Clean folder.
# Sub-folders (e.g. 2010/, 2015/) are scanned automatically.
NOISY_PATH      = r"C:\Internship Project\MyProject\datasets\Noise"
CLEAN_PATH      = r"C:\Internship Project\MyProject\datasets\Clean"

MODEL_SAVE_PATH = "sonar_unet_enhanced.h5"
CHECKPOINT_PATH = "checkpoints/best_model.h5"
OUTPUT_PATH     = "enhanced_output.jpg"
CLEANER_PATH    = "cleaner"

VALID_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
# ────────────────────────────────────────────────────────────────────────────


# ══════════════════════════ GPU CONFIG ══════════════════════════════════════
def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[GPU] {len(gpus)} GPU(s) configured.")
        except RuntimeError as e:
            print(f"[GPU] Config error: {e}")
    else:
        print("[GPU] No GPU detected — running on CPU.")


# ══════════════════════════ PREPROCESSING ═══════════════════════════════════
def apply_clahe_color(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_input_image(image: np.ndarray,
                            use_clahe: bool = True) -> np.ndarray:
    if use_clahe:
        image = apply_clahe_color(image)
    return image.astype('float32') / 255.0


# ══════════════════════════ DATASET ═════════════════════════════════════════
def collect_image_pairs(noisy_root: str, clean_root: str):
    pairs = []
    skipped = 0

    for dirpath, _, filenames in os.walk(noisy_root):
        for filename in sorted(filenames):
            if not filename.lower().endswith(VALID_EXT):
                continue

            noisy_file = os.path.join(dirpath, filename)
            rel_path   = os.path.relpath(noisy_file, noisy_root)
            clean_file = os.path.join(clean_root, rel_path)

            if not os.path.exists(clean_file):
                print(f"  [SKIP] No matching clean image for: {rel_path}")
                skipped += 1
                continue

            pairs.append((noisy_file, clean_file))

    return pairs, skipped


def collect_all_images(root: str):
    """Recursively collect every supported image path under root."""
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            if filename.lower().endswith(VALID_EXT):
                paths.append(os.path.join(dirpath, filename))
    return paths


def load_dataset(noisy_path: str,
                 clean_path: str,
                 img_size: int = IMG_SIZE,
                 use_clahe: bool = True):
    X, y, original_sizes, filenames = [], [], [], []
    loaded = skipped = 0

    pairs, skipped = collect_image_pairs(noisy_path, clean_path)

    for noisy_file, clean_file in pairs:
        noisy_img = cv2.imread(noisy_file, cv2.IMREAD_COLOR)
        clean_img = cv2.imread(clean_file, cv2.IMREAD_COLOR)

        if noisy_img is None or clean_img is None:
            print(f"  [ERROR] Failed to load: {os.path.basename(noisy_file)}")
            skipped += 1
            continue

        orig_h, orig_w = clean_img.shape[:2]
        original_sizes.append((orig_h, orig_w))
        filenames.append(os.path.basename(noisy_file))

        noisy_img = cv2.resize(noisy_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        clean_img = cv2.resize(clean_img, (img_size, img_size), interpolation=cv2.INTER_AREA)

        noisy_img = preprocess_input_image(noisy_img, use_clahe)
        clean_img = clean_img.astype('float32') / 255.0

        X.append(noisy_img)
        y.append(clean_img)
        loaded += 1

    print(f"\nDataset Summary:")
    print(f"  Loaded : {loaded} image pairs")
    print(f"  Skipped: {skipped} files")

    if loaded == 0:
        raise ValueError(
            f"No images loaded. Check that '{noisy_path}' and '{clean_path}' "
            "exist and contain matching filenames (including inside sub-folders)."
        )

    X = np.array(X)
    y = np.array(y)

    print(f"  X shape: {X.shape}  (dtype: {X.dtype})")
    print(f"  y shape: {y.shape}  (dtype: {y.dtype})")
    return X, y, original_sizes, filenames


# ══════════════════════════ AUGMENTATION ════════════════════════════════════
def augment_pair(noisy_img: np.ndarray, clean_img: np.ndarray):
    if np.random.rand() > 0.5:
        noisy_img = np.fliplr(noisy_img)
        clean_img = np.fliplr(clean_img)

    if np.random.rand() > 0.5:
        noisy_img = np.flipud(noisy_img)
        clean_img = np.flipud(clean_img)

    if np.random.rand() > 0.5:
        k = np.random.randint(1, 4)
        noisy_img = np.rot90(noisy_img, k=k)
        clean_img = np.rot90(clean_img, k=k)

    if np.random.rand() > 0.1:
        factor = np.random.uniform(0.85, 1.15)
        noisy_img = np.clip(noisy_img * factor, 0.0, 1.0)

    return noisy_img, clean_img


def create_augmented_dataset(X: np.ndarray, y: np.ndarray, augment_factor: int = 2):
    X_all = [X]
    y_all = [y]

    for aug_pass in range(augment_factor):
        X_batch, y_batch = [], []
        for i in range(len(X)):
            xa, ya = augment_pair(X[i].copy(), y[i].copy())
            X_batch.append(xa)
            y_batch.append(ya)
        X_all.append(np.array(X_batch))
        y_all.append(np.array(y_batch))
        print(f"  Augmentation pass {aug_pass + 1}/{augment_factor} complete.")

    X_out = np.concatenate(X_all, axis=0)
    y_out = np.concatenate(y_all, axis=0)
    print(f"  Dataset expanded: {len(X)} → {len(X_out)} pairs")
    return X_out, y_out


# ══════════════════════════ LOSS / METRICS ══════════════════════════════════
def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


def mae_loss(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def edge_loss(y_true, y_pred):
    sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
    sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)

    channels = tf.unstack(y_true, axis=-1)
    pred_ch  = tf.unstack(y_pred, axis=-1)

    loss = 0.0
    sx = tf.reshape(sobel_x, [3, 3, 1, 1])
    sy = tf.reshape(sobel_y, [3, 3, 1, 1])

    for tc, pc in zip(channels, pred_ch):
        tc = tf.expand_dims(tc, axis=-1)
        pc = tf.expand_dims(pc, axis=-1)

        et_x = tf.nn.conv2d(tc, sx, strides=[1, 1, 1, 1], padding='SAME')
        et_y = tf.nn.conv2d(tc, sy, strides=[1, 1, 1, 1], padding='SAME')
        ep_x = tf.nn.conv2d(pc, sx, strides=[1, 1, 1, 1], padding='SAME')
        ep_y = tf.nn.conv2d(pc, sy, strides=[1, 1, 1, 1], padding='SAME')

        edges_true = tf.sqrt(tf.square(et_x) + tf.square(et_y) + 1e-8)
        edges_pred = tf.sqrt(tf.square(ep_x) + tf.square(ep_y) + 1e-8)
        loss += tf.reduce_mean(tf.abs(edges_true - edges_pred))

    return loss / float(len(channels))


def gram_matrix(x):
    shape     = tf.shape(x)
    b, h, w, c = shape[0], shape[1], shape[2], shape[3]
    features  = tf.reshape(x, [b, h * w, c])
    gram      = tf.matmul(features, features, transpose_a=True)
    return gram / tf.cast(h * w * c, tf.float32)


def texture_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(gram_matrix(y_true) - gram_matrix(y_pred)))


def combined_loss(y_true, y_pred):
    return (0.40 * mae_loss(y_true, y_pred)
            + 0.25 * ssim_loss(y_true, y_pred)
            + 0.15 * edge_loss(y_true, y_pred)
            + 0.20 * texture_loss(y_true, y_pred))


def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)


def ssim_metric(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)


CUSTOM_OBJECTS = {
    'combined_loss': combined_loss,
    'psnr_metric':   psnr_metric,
    'ssim_metric':   ssim_metric,
    'ssim_loss':     ssim_loss,
    'mae_loss':      mae_loss,
    'edge_loss':     edge_loss,
    'texture_loss':  texture_loss,
    'gram_matrix':   gram_matrix,
}


# ══════════════════════════ MODEL ═══════════════════════════════════════════
def conv_block(x, filters, dropout_rate=0.1, use_batchnorm=True):
    x = Conv2D(filters, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = BatchNormalization()(x)
    x = Activation('elu')(x)
    x = Conv2D(filters, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = BatchNormalization()(x)
    x = Activation('elu')(x)
    if dropout_rate > 0.0:
        x = Dropout(dropout_rate)(x)
    return x


def residual_block(x, filters, use_batchnorm=True):
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = Conv2D(filters, (1, 1), padding='same',
                          kernel_initializer='he_normal')(shortcut)
        if use_batchnorm:
            shortcut = BatchNormalization()(shortcut)

    x = Conv2D(filters, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = BatchNormalization()(x)
    x = Activation('elu')(x)
    x = Conv2D(filters, (3, 3), padding='same', kernel_initializer='he_normal')(x)
    if use_batchnorm:
        x = BatchNormalization()(x)
    x = Add()([x, shortcut])
    x = Activation('elu')(x)
    return x


class BilinearResize(tf.keras.layers.Layer):
    def __init__(self, target_height, target_width, **kwargs):
        super().__init__(**kwargs)
        self.target_height = target_height
        self.target_width  = target_width

    def call(self, x):
        return tf.image.resize(x, [self.target_height, self.target_width],
                               method='bilinear')

    def get_config(self):
        config = super().get_config()
        config.update({'target_height': self.target_height,
                       'target_width':  self.target_width})
        return config


CUSTOM_OBJECTS['BilinearResize'] = BilinearResize

def texture_block(x, filters, dropout_rate=0.1, use_batchnorm=True):
    """Multi-scale texture encoder using parallel dilated convolutions.
    Each branch captures texture at a different spatial scale:
      dilation 1 = fine grain (pixel-level),  2 = mid-range,  4 = coarse.
    A 1x1 branch preserves the original feature context.
    All four branches are concatenated then fused back to `filters` channels.
    """
    f = filters // 4

    b1 = Conv2D(f, (3, 3), padding='same', dilation_rate=1,
                kernel_initializer='he_normal')(x)
    b2 = Conv2D(f, (3, 3), padding='same', dilation_rate=2,
                kernel_initializer='he_normal')(x)
    b4 = Conv2D(f, (3, 3), padding='same', dilation_rate=4,
                kernel_initializer='he_normal')(x)
    b0 = Conv2D(f, (1, 1), padding='same',
                kernel_initializer='he_normal')(x)

    merged = concatenate([b1, b2, b4, b0])
    if use_batchnorm:
        merged = BatchNormalization()(merged)
    merged = Activation('elu')(merged)

    merged = Conv2D(filters, (3, 3), padding='same',
                    kernel_initializer='he_normal')(merged)
    if use_batchnorm:
        merged = BatchNormalization()(merged)
    merged = Activation('elu')(merged)

    if dropout_rate > 0.0:
        merged = Dropout(dropout_rate)(merged)
    return merged



def attention_gate(x, g, filters):
    target_h = x.shape[1]
    target_w = x.shape[2]
    g = BilinearResize(target_h, target_w)(g)

    theta_x = Conv2D(filters, (1, 1), padding='same')(x)
    phi_g   = Conv2D(filters, (1, 1), padding='same')(g)
    added   = Add()([theta_x, phi_g])
    added   = Activation('relu')(added)
    psi     = Conv2D(1, (1, 1), padding='same')(added)
    psi     = Activation('sigmoid')(psi)
    return Multiply()([x, psi])


def build_unet(input_size=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS)):
    inputs = Input(input_size)

    c1 = conv_block(inputs, 64,  dropout_rate=0.1)
    p1 = MaxPooling2D((2, 2))(c1)
    c2 = texture_block(p1, 128, dropout_rate=0.1)
    p2 = MaxPooling2D((2, 2))(c2)
    c3 = texture_block(p2, 256, dropout_rate=0.2)
    p3 = MaxPooling2D((2, 2))(c3)
    c4 = conv_block(p3,    512, dropout_rate=0.2)
    p4 = MaxPooling2D((2, 2))(c4)

    b1 = residual_block(p4, 1024)

    u4 = UpSampling2D((2, 2))(b1)
    a4 = attention_gate(c4, u4, 512)
    u4 = concatenate([u4, a4])
    c5 = conv_block(u4, 512, dropout_rate=0.2)

    u3 = UpSampling2D((2, 2))(c5)
    a3 = attention_gate(c3, u3, 256)
    u3 = concatenate([u3, a3])
    c6 = conv_block(u3, 256, dropout_rate=0.2)

    u2 = UpSampling2D((2, 2))(c6)
    a2 = attention_gate(c2, u2, 128)
    u2 = concatenate([u2, a2])
    c7 = conv_block(u2, 128, dropout_rate=0.1)

    u1 = UpSampling2D((2, 2))(c7)
    a1 = attention_gate(c1, u1, 64)
    u1 = concatenate([u1, a1])
    c8 = conv_block(u1, 64, dropout_rate=0.1)

    outputs = Conv2D(IMG_CHANNELS, (1, 1), activation='sigmoid')(c8)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=combined_loss,
        metrics=['mae', psnr_metric, ssim_metric]
    )
    return model


# ══════════════════════════ CALLBACKS ═══════════════════════════════════════
def get_callbacks(checkpoint_path: str = CHECKPOINT_PATH):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    return [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True,
                      min_delta=1e-4, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7,
                          min_lr=1e-7, verbose=1),
        ModelCheckpoint(checkpoint_path, monitor='val_loss',
                        save_best_only=True, verbose=1),
    ]


# ══════════════════════════ TRAINING ════════════════════════════════════════
def train_model(model, X_train, y_train, X_val, y_val):
    print("\n" + "="*52)
    print("              TRAINING STARTED")
    print("="*52)
    print(f"  Training samples   : {len(X_train)}")
    print(f"  Validation samples : {len(X_val)}")
    print(f"  Batch size         : {BATCH_SIZE}")
    print(f"  Max epochs         : {EPOCHS} (early stopping active)")
    print(f"  Learning rate      : {LEARNING_RATE}")
    print(f"  Channels           : {IMG_CHANNELS} (3 = colour)")
    print(f"  Loss function      : Combined (L1 + SSIM + Edge)")
    print("="*52 + "\n")

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        shuffle=True,
        callbacks=get_callbacks(),
        verbose=1
    )
    return history


# ══════════════════════════ INFERENCE ═══════════════════════════════════════
def load_model_for_inference(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = tf.keras.models.load_model(model_path, custom_objects=CUSTOM_OBJECTS)
    print(f"  Model loaded from: {model_path}")
    return model


def enhance_images(model, X: np.ndarray) -> np.ndarray:
    return np.clip(model.predict(X, verbose=1), 0.0, 1.0)


def save_enhanced_image(enhanced: np.ndarray, output_path: str,
                        original_size=None):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    img_uint8 = (enhanced.squeeze() * 255).astype(np.uint8)

    if original_size is not None:
        orig_h, orig_w = original_size
        img_uint8 = cv2.resize(img_uint8, (orig_w, orig_h),
                               interpolation=cv2.INTER_CUBIC)

    cv2.imwrite(output_path, img_uint8)
    print(f"  Enhanced image saved → {output_path}")


def save_enhanced_batch(predicted: np.ndarray,
                        filenames: list,
                        original_sizes: list,
                        output_dir: str = CLEANER_PATH):
    os.makedirs(output_dir, exist_ok=True)
    for img, fname, orig_size in zip(predicted, filenames, original_sizes):
        stem     = os.path.splitext(fname)[0]
        out_path = os.path.join(output_dir, f"{stem}.png")
        save_enhanced_image(img, out_path, original_size=orig_size)
    print(f"\n  All {len(predicted)} enhanced images saved → {output_dir}/")


def preprocess_single_image(path: str, img_size: int = IMG_SIZE,
                             use_clahe: bool = True):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    original_size = img.shape[:2]
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    img = preprocess_input_image(img, use_clahe=use_clahe)
    return img.reshape(1, img_size, img_size, IMG_CHANNELS), original_size


def run_inference(model_path: str, input_path: str,
                  output_dir: str = "inferred_outputs",
                  use_clahe: bool = True):
    os.makedirs(output_dir, exist_ok=True)
    model = load_model_for_inference(model_path)

    if os.path.isfile(input_path):
        paths = [input_path]
    elif os.path.isdir(input_path):
        # FIX: use os.walk so sub-folders (2010/, 2015/, etc.) are included
        paths = collect_all_images(input_path)
        if not paths:
            raise ValueError(f"No supported images found in: {input_path}")
    else:
        raise ValueError(f"Input path does not exist: {input_path}")

    print(f"\n  Running inference on {len(paths)} image(s)...")
    for img_path in paths:
        basename = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(output_dir, f"{basename}.png")

        X, orig_size = preprocess_single_image(img_path, use_clahe=use_clahe)
        enhanced     = enhance_images(model, X)
        save_enhanced_image(enhanced[0], out_path, original_size=orig_size)

    print(f"\n  All outputs written to: {output_dir}/")


# ══════════════════════════ EVALUATION ══════════════════════════════════════
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    psnr_vals = tf.image.psnr(y_true, y_pred, max_val=1.0).numpy()
    ssim_vals = tf.image.ssim(y_true, y_pred, max_val=1.0).numpy()
    mae_vals  = np.mean(np.abs(y_true - y_pred), axis=(1, 2, 3))

    print("\n" + "="*48)
    print("         TEST SET EVALUATION METRICS")
    print("="*48)
    print(f"  PSNR  :  {np.mean(psnr_vals):.2f}  ±  {np.std(psnr_vals):.2f}  dB")
    print(f"  SSIM  :  {np.mean(ssim_vals):.4f}  ±  {np.std(ssim_vals):.4f}")
    print(f"  MAE   :  {np.mean(mae_vals):.4f}  ±  {np.std(mae_vals):.4f}")
    print("="*48 + "\n")
    return {
        'psnr': float(np.mean(psnr_vals)),
        'ssim': float(np.mean(ssim_vals)),
        'mae':  float(np.mean(mae_vals))
    }


# ══════════════════════════ PLOTS ═══════════════════════════════════════════
def _find_history_key(history_dict, base):
    if base in history_dict:
        return base
    for k in history_dict:
        if k.startswith(base):
            return k
    return None


def plot_training_history(history):
    targets = [
        ('loss',        'Combined Loss'),
        ('mae',         'MAE'),
        ('psnr_metric', 'PSNR (dB)'),
        ('ssim_metric', 'SSIM'),
    ]
    available = [
        (k, t) for base, t in targets
        for k in [_find_history_key(history.history, base)]
        if k is not None
    ]
    n = len(available)
    if n == 0:
        print("  [WARN] No metrics found in history to plot.")
        return

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (metric_key, title) in zip(axes, available):
        ax.plot(history.history[metric_key], label='Train',
                linewidth=2, color='steelblue')
        val_key = f'val_{metric_key}'
        if val_key in history.history:
            ax.plot(history.history[val_key], label='Validation',
                    linewidth=2, color='coral')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle('Sonar U-Net Training History', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Training history saved → training_history.png")


def visualize_results(X_test, y_test, predicted, original_sizes=None,
                      num_samples=4):
    num_samples = min(num_samples, len(X_test))
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes[np.newaxis, :]

    for i in range(num_samples):
        noisy    = X_test[i]
        clean    = y_test[i]
        enhanced = predicted[i]

        if original_sizes is not None and i < len(original_sizes):
            orig_h, orig_w = original_sizes[i]
            enh_display = cv2.resize(
                (enhanced * 255).astype(np.uint8),
                (orig_w, orig_h), interpolation=cv2.INTER_CUBIC
            ).astype('float32') / 255.0
        else:
            enh_display = enhanced

        psnr_val = tf.image.psnr(
            y_test[i:i+1], predicted[i:i+1], max_val=1.0).numpy()[0]
        ssim_val = tf.image.ssim(
            y_test[i:i+1], predicted[i:i+1], max_val=1.0).numpy()[0]

        axes[i, 0].imshow(cv2.cvtColor((noisy * 255).astype(np.uint8),
                                        cv2.COLOR_BGR2RGB))
        axes[i, 0].set_title('Noisy Input', fontsize=11, fontweight='bold')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(cv2.cvtColor((clean * 255).astype(np.uint8),
                                        cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title('Clean Target (GT)', fontsize=11, fontweight='bold')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(cv2.cvtColor((enh_display * 255).astype(np.uint8),
                                        cv2.COLOR_BGR2RGB))
        axes[i, 2].set_title(
            f'Enhanced Output\nPSNR: {psnr_val:.2f} dB  |  SSIM: {ssim_val:.4f}',
            fontsize=11, fontweight='bold'
        )
        axes[i, 2].axis('off')

    plt.suptitle('Sonar Image Enhancement Results', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('enhancement_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  Enhancement results saved → enhancement_results.png")


# ══════════════════════════ ENTRY POINT ═════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(description="Sonar U-Net Enhancement Pipeline")
    parser.add_argument('--mode',
                        choices=['train', 'infer', 'eval', 'refine', 'denoise'],
                        default='train')
    parser.add_argument('--model',      default=MODEL_SAVE_PATH)
    parser.add_argument('--input',      default=None)
    parser.add_argument('--output_dir', default='inferred_outputs')
    parser.add_argument('--no_clahe',   action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    configure_gpu()

    # ── DENOISE MODE (all Noise images → cleaner/) ────────────
    if args.mode == 'denoise':
        if not os.path.isdir(NOISY_PATH):
            print(f"[ERROR] Noise folder not found: {NOISY_PATH}")
            sys.exit(1)
        print(f"\n  Denoising all images from Noise/ → '{CLEANER_PATH}/'")
        run_inference(model_path=args.model, input_path=NOISY_PATH,
                      output_dir=CLEANER_PATH, use_clahe=not args.no_clahe)
        return

    # ── INFERENCE MODE ────────────────────────────────────────
    if args.mode == 'infer':
        if args.input is None:
            print("[ERROR] --input must be specified for infer mode.")
            sys.exit(1)
        run_inference(model_path=args.model, input_path=args.input,
                      output_dir=args.output_dir, use_clahe=not args.no_clahe)
        return

    # ── REFINE MODE (noisy/ → cleaner/) ───────────────────
    if args.mode == 'refine':
        if not os.path.isdir(NOISY_PATH):
            print(f"[ERROR] '{NOISY_PATH}/' not found. Run denoise mode first.")
            sys.exit(1)
        print(f"\n  Refining images from '{NOISY_PATH}/' → '{CLEANER_PATH}/'")
        run_inference(model_path=args.model, input_path=NOISY_PATH,
                      output_dir=CLEANER_PATH, use_clahe=not args.no_clahe)
        return

    # ── LOAD DATASET ──────────────────────────────────────────
    print("\n[1] Loading dataset...")
    X, y, original_sizes, filenames = load_dataset(
        NOISY_PATH, CLEAN_PATH,
        img_size=IMG_SIZE,
        use_clahe=not args.no_clahe
    )

    print("\n[2] Splitting train / test sets...")
    indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        indices, test_size=VALIDATION_SPLIT, random_state=RANDOM_SEED
    )
    X_train, X_test   = X[train_idx], X[test_idx]
    y_train, y_test   = y[train_idx], y[test_idx]
    test_orig_sizes   = [original_sizes[i] for i in test_idx]
    test_filenames    = [filenames[i] for i in test_idx]
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # ── EVAL MODE ─────────────────────────────────────────────
    if args.mode == 'eval':
        model     = load_model_for_inference(args.model)
        predicted = enhance_images(model, X_test)
        save_enhanced_batch(predicted, test_filenames, test_orig_sizes)
        compute_metrics(y_test, predicted)
        visualize_results(X_test, y_test, predicted,
                          original_sizes=test_orig_sizes, num_samples=4)
        return

    # ── TRAIN MODE ────────────────────────────────────────────
    print("\n[3] Augmenting TRAINING set only...")
    X_train, y_train = create_augmented_dataset(X_train, y_train, augment_factor=2)

    print("\n[4] Building Attention Residual U-Net...")
    model = build_unet(input_size=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS))
    model.summary()

    print("\n[5] Training model...")
    history = train_model(model, X_train, y_train, X_test, y_test)

    model.save(MODEL_SAVE_PATH)
    print(f"\n  Final model saved → {MODEL_SAVE_PATH}")

    plot_training_history(history)

    print("\n[6] Running inference on noise/ → cleaner/ ...")
    if not os.path.isdir(NOISY_PATH):
        print(f"  [WARN] '{NOISY_PATH}/' not found — skipping inference step.")
    else:
        run_inference(model_path=MODEL_SAVE_PATH, input_path=NOISY_PATH,
                      output_dir=CLEANER_PATH, use_clahe=not args.no_clahe)

    print("\n" + "="*52)
    print("  Pipeline complete. All outputs saved.")
    print("="*52 + "\n")


if __name__ == "__main__":
    main()