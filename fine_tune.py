import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

# ═══════════════════════════════════════
# ✅ Charger le modèle de base
# ═══════════════════════════════════════
print("⏳ Chargement du modèle de base...")
model = tf.keras.models.load_model('./models/asl_savedmodel')
print(f"✅ Modèle chargé !")

# ═══════════════════════════════════════
# ✅ Afficher la structure du modèle
# ═══════════════════════════════════════
print("\n📋 Structure du modèle :")
for i, layer in enumerate(model.layers):
    print(f"  {i:3d} → {layer.name:45s} {type(layer).__name__}")

# ═══════════════════════════════════════
# ✅ Dégeler les 30 dernières couches
# ═══════════════════════════════════════
total_layers = len(model.layers)
print(f"\n✅ Total couches : {total_layers}")

# Geler tout d'abord
for layer in model.layers:
    layer.trainable = False

# Dégeler les 30 dernières couches
for layer in model.layers[-30:]:
    layer.trainable = True

trainable = sum([1 for l in model.layers if l.trainable])
print(f"✅ Couches entraînables : {trainable} / {total_layers}")

# ═══════════════════════════════════════
# ✅ Recompiler avec LR très faible
# ═══════════════════════════════════════
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print("✅ Modèle recompilé !")

# ═══════════════════════════════════════
# ✅ Générateurs de données
# ═══════════════════════════════════════
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    brightness_range=[0.7, 1.3],
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=False,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    "./data/custom_train",
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_generator = train_datagen.flow_from_directory(
    "./data/custom_train",
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"✅ Train : {train_generator.samples} images")
print(f"✅ Val   : {val_generator.samples} images")
print(f"✅ Classes détectées : {train_generator.num_classes}")

# ═══════════════════════════════════════
# ✅ Callbacks
# ═══════════════════════════════════════
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        './models/asl_finetuned.h5',
        monitor='val_accuracy',
        save_best_only=True,
        save_format='h5',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

# ═══════════════════════════════════════
# ✅ Fine-Tuning
# ═══════════════════════════════════════
print("\n🚀 Démarrage du Fine-Tuning...")
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

# ═══════════════════════════════════════
# ✅ Sauvegarder le modèle final
# ═══════════════════════════════════════
model.save('./models/asl_finetuned', save_format='tf')
print("✅ Modèle fine-tuné sauvegardé → ./models/asl_finetuned")

# ═══════════════════════════════════════
# ✅ Courbes
# ═══════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'],
             label='Train', color='blue', marker='o')
axes[0].plot(history.history['val_accuracy'],
             label='Val',   color='orange', marker='o')
axes[0].set_title('Accuracy — Fine-Tuning')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Accuracy')
axes[0].legend(); axes[0].grid(True)

axes[1].plot(history.history['loss'],
             label='Train', color='blue', marker='o')
axes[1].plot(history.history['val_loss'],
             label='Val',   color='orange', marker='o')
axes[1].set_title('Loss — Fine-Tuning')
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('Loss')
axes[1].legend(); axes[1].grid(True)

plt.tight_layout()
plt.savefig('./models/finetuning_curves.png')
plt.show()
print("✅ Courbes sauvegardées → ./models/finetuning_curves.png")