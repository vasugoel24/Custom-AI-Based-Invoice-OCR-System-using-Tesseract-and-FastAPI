import re


def generate_description(text):
    text = text.lower()

    if "table" in text:
        return "Restaurant table bill detected"
    elif "invoice" in text:
        return "Invoice document detected"
    else:
        return "Document text extracted successfully"


def extract_fields(clean_text):
    data = {}

    # table number
    table = re.search(r"table\s*#?\s*(\d+)", clean_text, re.I)
    if table:
        data["table_no"] = table.group(1)

    # time
    time = re.search(r"time\s*[:\-]?\s*(\d+)", clean_text, re.I)
    if time:
        data["time"] = time.group(1)

    # extract numbers (bill items)
    amounts = re.findall(r"\d+\.\d{2}", clean_text)
    if amounts:
        data["items"] = amounts

    return data