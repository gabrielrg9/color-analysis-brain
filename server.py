from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from analyzer import analyze_skin_tone

app = FastAPI()

# --- THE VIP PASS (CORS FIX) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # This allows your React website to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# --------------------------------

@app.get("/")
def read_root():
    return {"message": "The Color Analysis API is Alive!"}

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    temp_filename = f"temp_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result_text = analyze_skin_tone(temp_filename)
        os.remove(temp_filename)
        return {"analysis_result": result_text}
    except Exception as e:
        return {"error": str(e)}