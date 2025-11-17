import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import os

DATA_DIR = "fruit_photos"
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
SEED = 123

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.12),
])

IMG_SHAPE = IMG_SIZE + (3,)
base_model = tf.keras.applications.MobileNetV2(input_shape=IMG_SHAPE,
                                               include_top=False,
                                               weights="imagenet")
base_model.trainable = False

preprocess_input = tf.keras.layers.Rescaling(1./255)
inputs = tf.keras.Input(shape=IMG_SHAPE)
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

checkpoint_cb = tf.keras.callbacks.ModelCheckpoint("best_fruit_model.h5",
                                                   save_best_only=True)
earlystop_cb = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

model.summary()

initial_epochs = 8
history1 = model.fit(train_ds,
                     epochs=initial_epochs,
                     validation_data=val_ds,
                     callbacks=[checkpoint_cb, earlystop_cb])

base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False
for layer in base_model.layers[fine_tune_at:]:
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

fine_tune_epochs = 10
total_epochs = initial_epochs + fine_tune_epochs

history2 = model.fit(train_ds,
                     epochs=total_epochs,
                     initial_epoch=history1.epoch[-1],
                     validation_data=val_ds,
                     callbacks=[checkpoint_cb, earlystop_cb])

loss, acc = model.evaluate(val_ds)
print(f"Validation accuracy: {acc:.3f}, loss: {loss:.3f}")

from tensorflow.keras.preprocessing import image

def predict_image(img_path, model, class_names, img_size=IMG_SIZE):
    img = image.load_img(img_path, target_size=img_size)
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0) / 255.0
    probs = model.predict(arr)
    pred = np.argmax(probs, axis=1)[0]
    return class_names[pred], probs[0]

print(predict_image("images3.jpg", model, class_names))



