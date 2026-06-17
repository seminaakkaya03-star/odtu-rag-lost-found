"""
1. ADIM (genisletilmis): Gorsellerden OCR ile metin cikarip JSON'a kaydet.
Sonraki chunking/embedding denemeleri bu JSON'u okuyacak.
"""
import os
import json
import easyocr
from tqdm import tqdm

IMAGE_FOLDER = "data/odtu_lost_found_images"
OUTPUT_PATH = "data/ocr_results.json"

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

print("Turkce ve Ingilizce OCR Modeli yukleniyor...")
reader = easyocr.Reader(['tr', 'en'])

image_files = [f for f in os.listdir(IMAGE_FOLDER) if f.endswith(".jpg")]
image_files.sort()

print(f"\nKlasorde toplam {len(image_files)} adet gorsel bulundu. Tarama basliyor...\n")

results = []
for file_name in tqdm(image_files, desc="Fotograflar Okunuyor"):
    file_path = os.path.join(IMAGE_FOLDER, file_name)
    try:
        ocr_result = reader.readtext(file_path, detail=0)
        extracted_text = " ".join(ocr_result).strip()
    except Exception as e:
        print(f"\nHATA - {file_name}: {e}")
        extracted_text = ""

    results.append({
        "file_name": file_name,
        "post_id": file_name.split("_")[0],
        "text": extracted_text,
    })

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n--- TAMAMLANDI: {len(results)} kayit '{OUTPUT_PATH}' dosyasina yazildi. ---")
