from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io

from ocr import extract_text
from utils import generate_description, extract_fields

app = FastAPI()


@app.post("/read-bill/")
async def read_bill(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read()))

    raw_text, clean_text = extract_text(image)

    structured = extract_fields(clean_text)
    description = generate_description(clean_text)

    return {
        "raw_text": raw_text,
        "clean_text": clean_text,
        "structured_data": structured,
        "description": description
    }