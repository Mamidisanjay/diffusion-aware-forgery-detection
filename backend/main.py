import logging
import os
import tempfile
from typing import Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from predict_final import predict_image

app = FastAPI(title="FatFormer Inference API")

logger = logging.getLogger("fatformer.api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"],
)


async def _save_upload_to_temp(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename or "")[1] or ".jpg"
    fd, path = tempfile.mkstemp(prefix="fatformer_", suffix=suffix)
    os.close(fd)
    try:
        content = await upload.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")
        with open(path, "wb") as handle:
            handle.write(content)
        return path
    finally:
        try:
            await upload.close()
        except Exception:
            pass


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    temp_path = None
    try:
        temp_path = await _save_upload_to_temp(file)
        result = predict_image(temp_path)

        if not isinstance(result, dict) or "prediction" not in result:
            raise HTTPException(status_code=500, detail="Invalid model response.")

        return {
            "prediction": result.get("prediction"),
            "confidence": result.get("confidence"),
            "probabilities": result.get("probabilities"),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
