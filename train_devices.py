import json
from pathlib import Path

from tensorflow import keras
from tensorflow.keras import layers


# Настройки
project_dir = Path(__file__).absolute().parent
data_dir = project_dir / "dataset"
image_size = (96, 96)
batch_size = 16
epochs = 20
keras.utils.set_random_seed(42)

# Загружаем готовые папки. Keras берёт названия классов из train.
train_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "train"),
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
)
class_names = train_ds.class_names
if len(class_names) < 2:
    raise SystemExit("В dataset/train нужны как минимум две папки классов.")

# В val используем тот же порядок классов, что и в train.
val_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "val"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
    shuffle=False,
)

# CNN. Измените отмеченные слои для своего задания.
model = keras.Sequential([
    keras.Input(shape=(96, 96, 3)),

    layers.Rescaling(1.0 / 255),

    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),

    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),

    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(16, activation="relu"),
    layers.Dropout(0.2),

    layers.Dense(len(class_names), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )
    ]
)

# Сохраняем модель и порядок классов для веб-сервиса.
model.save(project_dir / "model.keras")
(project_dir / "classes.json").write_text(json.dumps(class_names, ensure_ascii=False), encoding="utf-8")
print("Модель сохранена в model.keras, классы — в classes.json.")

# После обучения загружаем test с тем же размером фото и порядком классов.
test_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "test"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,
)
# evaluate() считает метрики на test без обновления весов.
metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
print(f"Тестовая accuracy: {metrics['accuracy']:.1%}")
