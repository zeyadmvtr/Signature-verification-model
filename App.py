from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io

app = FastAPI()

# Load model
model = load_model("model.h5")

# Class names
class_names = ["Fake", "Real"]  # عدلهم حسب ترتيب الداتا عندك


def preprocess_image(image):
    image = image.resize((128, 128))
    image = np.array(image)

    # لو الصورة grayscale حولها RGB
    if image.shape[-1] != 3:
        image = np.stack((image,) * 3, axis=-1)

    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    return image


@app.get("/")
def home():
    return {"message": "AI Model API Running Successfully"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        processed_image = preprocess_image(image)

        prediction = model.predict(processed_image)

        predicted_class = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        result = {
            "prediction": class_names[predicted_class],
            "confidence": round(confidence * 100, 2)
        }

        return JSONResponse(content=result)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )