import pytesseract
from PIL import Image
import re

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_text(image: Image.Image):
    raw = pytesseract.image_to_string(image)

    # basic cleanup
    clean = raw.replace("\n", " ")
    clean = re.sub(r"[^\w\s\.\:\-\#]", "", clean)  # remove weird symbols
    clean = re.sub(r"\s+", " ", clean).strip()

    return raw, clean