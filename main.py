from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import traceback
import mysql.connector
from datetime import datetime

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# MySQL connection
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",  # Change if needed
        password="",  # Replace with your MySQL password
        database="asr_db"
    )

# Initialize Whisper model
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "openai/whisper-large-v3"

try:
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )
except Exception as e:
    print("Error loading model or processor:", e)
    raise


@app.get("/")
def root():
    return {"message": "Whisper ASR API is running."}


@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    try:
        # Save uploaded file
        file_location = f"temp_audio_{file.filename}"
        with open(file_location, "wb") as buffer:
            buffer.write(await file.read())

        # Transcribe the audio
        result = pipe(file_location)

        transcription_text = result["text"]

        # Save to database
        conn = get_db_connection()
        cursor = conn.cursor()
        query = "INSERT INTO transcriptions (filename, transcription) VALUES (%s, %s)"
        values = (file.filename, transcription_text)
        cursor.execute(query, values)
        conn.commit()
        cursor.close()
        conn.close()

        return {
            "filename": file.filename,
            "text": transcription_text
        }

    except Exception as e:
        error_trace = traceback.format_exc()
        print(error_trace)
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "traceback": error_trace
            }
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)