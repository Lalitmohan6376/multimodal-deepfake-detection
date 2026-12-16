from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

try:
    from model_service import (
        ALLOWED_AUDIO_EXTENSIONS,
        ALLOWED_IMAGE_EXTENSIONS,
        DeepfakeModelService,
        ServiceError,
    )
except ImportError:
    from backend.model_service import (
        ALLOWED_AUDIO_EXTENSIONS,
        ALLOWED_IMAGE_EXTENSIONS,
        DeepfakeModelService,
        ServiceError,
    )


BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": "*",
            "methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type"],
        }
    },
)

service = DeepfakeModelService()


def _error_response(
    message: str,
    code: str,
    status_code: int,
    hint: str | None = None,
) -> tuple[Response, int]:
    payload: dict[str, Any] = {
        "status": "error",
        "error": {
            "code": code,
            "message": message,
        },
    }
    if hint:
        payload["error"]["hint"] = hint
    return jsonify(payload), status_code


@app.errorhandler(ServiceError)
def handle_service_error(err: ServiceError) -> tuple[Response, int]:
    return _error_response(err.message, err.code, err.status_code, err.hint)


@app.errorhandler(413)
def handle_payload_too_large(_err: HTTPException) -> tuple[Response, int]:
    return _error_response(
        "Uploaded file exceeds the maximum allowed payload size of 30 MB.",
        code="PAYLOAD_TOO_LARGE",
        status_code=413,
        hint="Please compress or trim the media file before uploading.",
    )


@app.errorhandler(HTTPException)
def handle_http_exception(err: HTTPException) -> tuple[Response, int]:
    if request.path.startswith("/api/"):
        return _error_response(
            err.description or err.name,
            code=err.name.upper().replace(" ", "_"),
            status_code=err.code or 500,
        )
    return err.get_response()


@app.errorhandler(Exception)
def handle_unexpected_error(err: Exception) -> tuple[Response, int]:
    app.logger.exception("Unhandled server exception: %s", err)
    return _error_response(
        "An unexpected internal server error occurred while processing the request.",
        code="INTERNAL_SERVER_ERROR",
        status_code=500,
        hint="Check backend server logs for detailed diagnostics.",
    )


@app.route("/")
def serve_frontend() -> Response:
    if (FRONTEND_DIR / "index.html").exists():
        return send_from_directory(FRONTEND_DIR, "index.html")
    return jsonify(
        {
            "status": "ok",
            "message": "Deepfake Detection API is running. Frontend index.html not found.",
        }
    )


@app.route("/api/health", methods=["GET"])
def api_health() -> tuple[Response, int]:
    status = service.health_status()
    http_code = 200 if status["artifacts_available"] else 503
    return jsonify(status), http_code


@app.route("/api/predict/image", methods=["POST"])
def api_predict_image() -> tuple[Response, int]:
    file_storage = request.files.get("file") or request.files.get("image")
    result = service.predict_image(file_storage)
    return jsonify(result), 200


@app.route("/api/predict/audio", methods=["POST"])
def api_predict_audio() -> tuple[Response, int]:
    file_storage = request.files.get("file") or request.files.get("audio")
    result = service.predict_audio(file_storage)
    return jsonify(result), 200


@app.route("/api/predict", methods=["POST"])
def api_predict_unified() -> tuple[Response, int]:
    mode = (request.form.get("mode") or "auto").strip().lower()
    file_storage = (
        request.files.get("file")
        or request.files.get("image")
        or request.files.get("audio")
    )

    if mode == "image":
        return jsonify(service.predict_image(file_storage)), 200
    if mode == "audio":
        return jsonify(service.predict_audio(file_storage)), 200

    if file_storage is None or not file_storage.filename:
        raise ServiceError(
            message="No media file was provided.",
            code="MISSING_FILE",
            status_code=400,
            hint="Upload an image or audio file using the 'file' form field.",
        )

    ext = Path(file_storage.filename).suffix.lower()
    mime = (file_storage.mimetype or "").lower()

    if ext in ALLOWED_IMAGE_EXTENSIONS or mime.startswith("image/"):
        return jsonify(service.predict_image(file_storage)), 200
    if ext in ALLOWED_AUDIO_EXTENSIONS or mime.startswith("audio/"):
        return jsonify(service.predict_audio(file_storage)), 200

    raise ServiceError(
        message=f"Could not determine media modality for '{file_storage.filename}'.",
        code="UNKNOWN_MODALITY",
        status_code=415,
        hint="Upload a supported image (JPG, PNG, WEBP) or audio (WAV, MP3, OGG, M4A) file.",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") or os.environ.get("RENDER") else "127.0.0.1"
    print("Initializing Deepfake Detection models...")
    service.load_models()
    print(f"Models loaded and warmed up. Starting Flask server on http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
