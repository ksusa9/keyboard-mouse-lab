import io
import json
import base64
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
from fastapi import FastAPI, Request, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates


# Пути к файлам
ROOT = Path(__file__).resolve().parent

# Загрузка обученной модели
model = tf.keras.models.load_model(ROOT / "model.keras")

# Загрузка названий классов
class_names = json.loads(
    (ROOT / "classes.json").read_text(encoding="utf-8")
)

# Названия классов на русском языке
class_labels = {
    "keyboard": "Клавиатура",
    "mouse": "Компьютерная мышь"
}

# Создание веб-приложения
app = FastAPI()

templates = Jinja2Templates(
    directory=str(ROOT / "templates")
)

IMAGE_SIZE = (96, 96)


# Главная страница
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="devices_index.html",
        context={
            "result": None,
            "confidence": None,
            "probabilities": None,
            "image_data": None,
            "error": None
        }
    )


# Распознавание изображения
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...)
):
    try:
        # Чтение загруженного изображения
        contents = await file.read()

        image = Image.open(io.BytesIO(contents))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        # Подготовка изображения для отображения
        preview = image.copy()
        preview.thumbnail((800, 800))

        buffer = io.BytesIO()
        preview.save(buffer, format="JPEG")

        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # Подготовка изображения для нейросети
        img_array = np.array(image, dtype=np.float32)

        img_array = tf.image.resize(
            img_array,
            IMAGE_SIZE,
            method="bilinear"
        )

        img_array = tf.expand_dims(img_array, axis=0)

        # Получение предсказания
        predictions = model.predict(
            img_array, verbose=0
        )[0]

        # Определение класса
        class_index = int(np.argmax(predictions))

        predicted_class = class_names[class_index]

        result = class_labels.get(
            predicted_class, predicted_class
        )

        # Уверенность модели
        confidence = round(
            float(predictions[class_index]) * 100, 2
        )

        # Вероятности для каждого класса
        probabilities = {}

        for i, class_name in enumerate(class_names):
            label = class_labels.get(
                class_name, class_name
            )

            probabilities[label] = round(
                float(predictions[i]) * 100, 2
            )

        # Вывод результата на страницу
        return templates.TemplateResponse(
            request=request,
            name="devices_index.html",
            context={
                "result": result,
                "confidence": confidence,
                "probabilities": probabilities,
                "image_data": image_data,
                "error": None
            }
        )

    except Exception as e:
        print("Ошибка:", e)

        return templates.TemplateResponse(
            request=request,
            name="devices_index.html",
            context={
                "result": None,
                "confidence": None,
                "probabilities": None,
                "image_data": None,
                "error": "Не удалось обработать изображение."
            }
        )