from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Suppress verbose TensorFlow C++ INFO logs & minimize memory overhead on 512MB cloud instances
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

IMAGE_MODEL_PATH = MODELS_DIR / "deepfake_model.keras"
AUDIO_MODEL_PATH = MODELS_DIR / "audio_deepfake_model.keras"
AUDIO_SCALER_PATH = MODELS_DIR / "audio_scaler.pkl"

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".webm", ".opus"}

MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_AUDIO_BYTES = 30 * 1024 * 1024  # 30 MB

CLASS_NAMES = ("fake", "real")  # 0 -> fake, 1 -> real (verified from both notebooks)


class ServiceError(Exception):
    """Structured error carrying an HTTP status code and machine-readable code."""

    def __init__(
        self,
        message: str,
        code: str = "BAD_REQUEST",
        status_code: int = 400,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.hint = hint


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg executable from PATH or common Windows WinGet package locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    winget_root = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if winget_root.exists():
        for exe in winget_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
            if exe.is_file():
                return str(exe)
    return None


class DeepfakeModelService:
    """Loads image and audio Keras models once and serves thread-safe predictions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tf: Any = None
        self._load_error: str | None = None
        self.image_model: Any = None
        self.audio_model: Any = None
        self.audio_scaler: Any = None
        self.ffmpeg_path: str | None = _find_ffmpeg()

    def _get_tf(self) -> Any:
        if self._tf is None:
            import tensorflow as tf

            try:
                tf.config.threading.set_intra_op_parallelism_threads(1)
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except RuntimeError:
                pass
            self._tf = tf
        return self._tf

    def _release_unused_model_if_constrained(self, keep: str) -> None:
        """On low-RAM cloud containers (e.g. Render 512MB), keep only the active model in memory."""
        if not (os.environ.get("RENDER") or os.environ.get("PORT")):
            return
        released = False
        if keep != "image" and self.image_model is not None:
            self.image_model = None
            released = True
        if keep != "audio" and self.audio_model is not None:
            self.audio_model = None
            self.audio_scaler = None
            released = True
        if released:
            if self._tf is not None:
                self._tf.keras.backend.clear_session()
            gc.collect()

    def load_image_model(self) -> None:
        """Lazily load the image Keras model."""
        if self.image_model is not None:
            return
        with self._lock:
            if self.image_model is not None:
                return
            try:
                self._release_unused_model_if_constrained(keep="image")
                if not IMAGE_MODEL_PATH.exists():
                    raise FileNotFoundError(f"Required model artifact missing: {IMAGE_MODEL_PATH}")
                tf = self._get_tf()
                self.image_model = tf.keras.models.load_model(IMAGE_MODEL_PATH, compile=False)
                self._load_error = None
            except Exception as exc:
                self._load_error = str(exc)
                raise ServiceError(
                    message=f"Failed to initialize image detection model: {exc}",
                    code="MODEL_LOAD_FAILED",
                    status_code=500,
                    hint="Verify that files inside the 'models/' directory are intact.",
                ) from exc

    def load_audio_model(self) -> None:
        """Lazily load the audio Keras model and StandardScaler."""
        if self.audio_model is not None and self.audio_scaler is not None:
            return
        with self._lock:
            if self.audio_model is not None and self.audio_scaler is not None:
                return
            try:
                import joblib

                self._release_unused_model_if_constrained(keep="audio")
                for required_path in (AUDIO_MODEL_PATH, AUDIO_SCALER_PATH):
                    if not required_path.exists():
                        raise FileNotFoundError(f"Required model artifact missing: {required_path}")
                tf = self._get_tf()
                self.audio_model = tf.keras.models.load_model(AUDIO_MODEL_PATH, compile=False)
                self.audio_scaler = joblib.load(AUDIO_SCALER_PATH)
                self._load_error = None
            except Exception as exc:
                self._load_error = str(exc)
                raise ServiceError(
                    message=f"Failed to initialize audio detection model: {exc}",
                    code="MODEL_LOAD_FAILED",
                    status_code=500,
                    hint="Verify that files inside the 'models/' directory are intact.",
                ) from exc

    def load_models(self) -> None:
        """Load both Keras models and the audio StandardScaler."""
        self.load_image_model()
        self.load_audio_model()

    def health_status(self) -> dict[str, Any]:
        """Return lightweight server readiness and artifact status without blocking on heavy imports."""
        image_artifact_ok = IMAGE_MODEL_PATH.exists()
        audio_artifact_ok = AUDIO_MODEL_PATH.exists() and AUDIO_SCALER_PATH.exists()
        all_artifacts_ok = image_artifact_ok and audio_artifact_ok
        models_loaded = (
            self.image_model is not None
            and self.audio_model is not None
            and self.audio_scaler is not None
        )
        return {
            "status": "ready" if all_artifacts_ok else "error",
            "artifacts_available": all_artifacts_ok,
            "models_loaded": models_loaded,
            "load_error": self._load_error,
            "tensorflow_version": self._tf.__version__ if self._tf is not None else "lazy",
            "ffmpeg_available": bool(self.ffmpeg_path),
            "models": {
                "image": {
                    "loaded": self.image_model is not None,
                    "artifact_present": image_artifact_ok,
                    "artifact": IMAGE_MODEL_PATH.name,
                    "input_shape": [128, 128, 3],
                    "supported_extensions": sorted(ALLOWED_IMAGE_EXTENSIONS),
                    "max_size_mb": MAX_IMAGE_BYTES // (1024 * 1024),
                },
                "audio": {
                    "loaded": self.audio_model is not None and self.audio_scaler is not None,
                    "artifact_present": audio_artifact_ok,
                    "artifact": AUDIO_MODEL_PATH.name,
                    "scaler": AUDIO_SCALER_PATH.name,
                    "input_features": 40,
                    "sample_rate": 22050,
                    "analysis_duration_sec": 3,
                    "supported_extensions": sorted(ALLOWED_AUDIO_EXTENSIONS),
                    "max_size_mb": MAX_AUDIO_BYTES // (1024 * 1024),
                },
            },
        }

    @staticmethod
    def _validate_upload(
        file_storage: FileStorage | None,
        allowed_extensions: set[str],
        max_bytes: int,
        media_label: str,
    ) -> tuple[str, str, bytes]:
        if file_storage is None or not file_storage.filename:
            raise ServiceError(
                message=f"No {media_label} file was provided in the request.",
                code="MISSING_FILE",
                status_code=400,
                hint=f"Attach a valid {media_label} file using the 'file' form field.",
            )

        raw_name = file_storage.filename
        safe_name = secure_filename(raw_name) or f"upload{Path(raw_name).suffix.lower()}"
        ext = Path(raw_name).suffix.lower()

        if ext not in allowed_extensions:
            supported = ", ".join(sorted(allowed_extensions))
            raise ServiceError(
                message=f"Unsupported {media_label} format '{ext or 'unknown'}'.",
                code="UNSUPPORTED_FORMAT",
                status_code=415,
                hint=f"Please upload one of: {supported}",
            )

        payload = file_storage.read()
        if not payload:
            raise ServiceError(
                message=f"The uploaded {media_label} file '{safe_name}' is empty (0 bytes).",
                code="EMPTY_FILE",
                status_code=400,
                hint="Choose a non-empty media file and try again.",
            )

        if len(payload) > max_bytes:
            limit_mb = max_bytes // (1024 * 1024)
            raise ServiceError(
                message=f"{media_label.capitalize()} file exceeds the {limit_mb} MB size limit.",
                code="FILE_TOO_LARGE",
                status_code=413,
                hint=f"Compress or trim the file to under {limit_mb} MB.",
            )

        return safe_name, ext, payload

    def predict_image(self, file_storage: FileStorage | None) -> dict[str, Any]:
        """Preprocess an uploaded image to 128x128 RGB [0, 255] and classify Real vs Fake."""
        self.load_image_model()
        safe_name, ext, payload = self._validate_upload(
            file_storage, ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_BYTES, "image"
        )

        started = time.perf_counter()
        try:
            from io import BytesIO

            with Image.open(BytesIO(payload)) as img:
                orig_format = img.format or ext.lstrip(".").upper()
                img_transposed = ImageOps.exif_transpose(img)
                orig_width, orig_height = img_transposed.size
                if orig_width < 8 or orig_height < 8:
                    raise ServiceError(
                        message="Image dimensions are too small for reliable analysis.",
                        code="IMAGE_TOO_SMALL",
                        status_code=400,
                        hint="Use an image at least 32x32 pixels in size.",
                    )

                rgb_img = img_transposed.convert("RGB")
                resized = rgb_img.resize((128, 128), Image.Resampling.BILINEAR)
                # Model begins with Rescaling(1./127.5, offset=-1), so input stays in [0, 255] float32.
                tensor = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
        except ServiceError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ServiceError(
                message="The uploaded file could not be decoded as a valid image.",
                code="CORRUPT_IMAGE",
                status_code=400,
                hint="Ensure the file is an uncorrupted JPG, PNG, WEBP, or BMP image.",
            ) from exc

        with self._lock:
            assert self.image_model is not None
            probs = self.image_model(tensor, training=False).numpy()[0]

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        prob_fake = float(probs[0])
        prob_real = float(probs[1])
        predicted_idx = int(np.argmax(probs))
        label = CLASS_NAMES[predicted_idx]
        confidence = round(max(prob_fake, prob_real) * 100, 2)

        return {
            "status": "success",
            "media_type": "image",
            "prediction": label.upper(),
            "label": label.capitalize(),
            "is_fake": label == "fake",
            "confidence": confidence,
            "probabilities": {
                "fake": round(prob_fake * 100, 2),
                "real": round(prob_real * 100, 2),
            },
            "inference_ms": elapsed_ms,
            "metadata": {
                "filename": safe_name,
                "format": orig_format,
                "dimensions": f"{orig_width} × {orig_height}",
                "width": orig_width,
                "height": orig_height,
                "input_tensor": "128 × 128 × 3 RGB",
                "file_size_bytes": len(payload),
            },
            "model_info": {
                "name": "MobileNetV2 Visual Forensics",
                "architecture": "MobileNetV2 + GlobalAvgPool + Dense(128) + Softmax(2)",
                "benchmark_accuracy": 75.02,
            },
        }

    @staticmethod
    def _slaney_mel_filterbank(
        sr: int = 22050, n_fft: int = 2048, n_mels: int = 128
    ) -> np.ndarray:
        """Build Slaney-normalized Mel filterbank matching librosa defaults."""
        fmin = 0.0
        fmax = sr / 2.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0

        def hz_to_mel(freqs: np.ndarray) -> np.ndarray:
            mels = freqs / f_sp
            mask = freqs >= min_log_hz
            return np.where(
                mask,
                min_log_mel + np.log(np.maximum(freqs, 1e-12) / min_log_hz) / logstep,
                mels,
            )

        def mel_to_hz(mels: np.ndarray) -> np.ndarray:
            freqs = f_sp * mels
            mask = mels >= min_log_mel
            return np.where(
                mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs
            )

        edges = mel_to_hz(
            np.linspace(
                float(hz_to_mel(np.array([fmin]))[0]),
                float(hz_to_mel(np.array([fmax]))[0]),
                n_mels + 2,
            )
        )
        fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        fdiff = np.diff(edges)
        ramps = np.subtract.outer(edges, fftfreqs)
        weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float64)
        for i in range(n_mels):
            lower = -ramps[i] / fdiff[i]
            upper = ramps[i + 2] / fdiff[i + 1]
            weights[i] = np.maximum(0.0, np.minimum(lower, upper))

        enorm = 2.0 / (edges[2 : n_mels + 2] - edges[:n_mels])
        weights *= enorm[:, np.newaxis]
        return weights.astype(np.float32)

    def _extract_audio_features(
        self, audio: np.ndarray, sr: int = 22050, n_mfcc: int = 40
    ) -> tuple[np.ndarray, float, float]:
        """Compute 40 mean MFCCs, zero-crossing rate, and spectral centroid without Numba."""
        import scipy.fft

        n_fft = 2048
        hop_length = 512
        y = np.asarray(audio, dtype=np.float32)
        y_pad = np.pad(y, n_fft // 2, mode="constant")
        win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
        n_frames = 1 + (len(y_pad) - n_fft) // hop_length
        strides = (y_pad.strides[0] * hop_length, y_pad.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            y_pad, shape=(n_frames, n_fft), strides=strides
        )

        stft_mag = np.abs(np.fft.rfft(frames * win, axis=1)).T.astype(np.float32)
        stft_pow = stft_mag**2

        mel_basis = self._slaney_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=128)
        mel_spec = np.dot(mel_basis, stft_pow)
        log_spec = 10.0 * np.log10(np.maximum(1e-10, mel_spec))
        log_spec = np.maximum(log_spec, log_spec.max() - 80.0)

        mfcc_matrix = scipy.fft.dct(log_spec, axis=0, type=2, norm="ortho")[:n_mfcc]
        mfcc_mean = np.mean(mfcc_matrix, axis=1)

        # Zero-crossing rate & spectral centroid for UI telemetry
        zcr = float(np.mean(np.abs(np.diff(np.signbit(frames), axis=1))))
        fftfreqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
        mag_sum = np.maximum(1e-10, np.sum(stft_mag, axis=0))
        centroid = float(np.mean(np.sum(fftfreqs[:, None] * stft_mag, axis=0) / mag_sum))

        return mfcc_mean, zcr, centroid

    def _decode_audio_to_mono(self, src_path: Path) -> tuple[np.ndarray, int, float]:
        """Decode up to 3.0s audio to 22050Hz mono using soundfile+scipy, or ffmpeg fallback."""
        import scipy.signal
        import soundfile as sf

        target_sr = 22050
        full_info_duration = 0.0
        try:
            info = sf.info(str(src_path))
            full_info_duration = float(info.duration)
            max_frames = max(1, int(info.samplerate * 3.0))
            audio, orig_sr = sf.read(str(src_path), frames=max_frames, dtype="float32")
            if audio is not None and len(audio) > 0:
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                audio = np.asarray(audio, dtype=np.float32)
                if orig_sr != target_sr:
                    g = math.gcd(target_sr, int(orig_sr))
                    audio = scipy.signal.resample_poly(
                        audio, target_sr // g, int(orig_sr) // g
                    ).astype(np.float32)
                actual_dur = (
                    full_info_duration
                    if full_info_duration > 0
                    else float(len(audio) / target_sr)
                )
                return audio, target_sr, actual_dur
        except Exception:
            pass

        if not self.ffmpeg_path:
            raise ServiceError(
                message="Could not decode this audio format with installed codecs.",
                code="AUDIO_DECODE_FAILED",
                status_code=400,
                hint="Try uploading a standard WAV, FLAC, OGG, or MP3 audio file.",
            )

        converted_fd, converted_name = tempfile.mkstemp(suffix=".wav")
        os.close(converted_fd)
        converted_path = Path(converted_name)
        try:
            proc = subprocess.run(
                [
                    self.ffmpeg_path,
                    "-y",
                    "-i",
                    str(src_path),
                    "-t",
                    "3",
                    "-ar",
                    str(target_sr),
                    "-ac",
                    "1",
                    str(converted_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
                check=False,
            )
            if proc.returncode != 0 or not converted_path.exists():
                raise ServiceError(
                    message="Audio file appears corrupted or contains no readable audio stream.",
                    code="CORRUPT_AUDIO",
                    status_code=400,
                    hint="Verify the file plays locally and re-upload in WAV, MP3, OGG, or M4A format.",
                )
            audio, sr = sf.read(str(converted_path), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            dur = full_info_duration if full_info_duration > 0 else float(len(audio) / sr)
            return np.asarray(audio, dtype=np.float32), int(sr), dur
        finally:
            converted_path.unlink(missing_ok=True)

    def predict_audio(self, file_storage: FileStorage | None) -> dict[str, Any]:
        """Extract 40 mean MFCC coefficients over 3s audio, scale, and classify Real vs Fake."""
        self.load_audio_model()

        safe_name, ext, payload = self._validate_upload(
            file_storage, ALLOWED_AUDIO_EXTENSIONS, MAX_AUDIO_BYTES, "audio"
        )

        started = time.perf_counter()
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=ext)
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)

        try:
            tmp_path.write_bytes(payload)
            audio, sr, total_duration = self._decode_audio_to_mono(tmp_path)

            if len(audio) < int(sr * 0.1):
                raise ServiceError(
                    message="Audio clip is shorter than 0.1 seconds.",
                    code="AUDIO_TOO_SHORT",
                    status_code=400,
                    hint="Provide at least 0.5 to 3 seconds of spoken audio for accurate analysis.",
                )

            rms = float(np.sqrt(np.mean(np.square(audio))))
            if rms < 1e-6:
                raise ServiceError(
                    message="Uploaded audio contains only silence.",
                    code="SILENT_AUDIO",
                    status_code=400,
                    hint="Record or upload a clip with audible speech.",
                )

            mfcc_mean, zcr, centroid = self._extract_audio_features(audio, sr=sr, n_mfcc=40)

            if not np.all(np.isfinite(mfcc_mean)):
                raise ServiceError(
                    message="Audio produced non-finite acoustic features.",
                    code="FEATURE_EXTRACTION_FAILED",
                    status_code=400,
                    hint="Try converting the file to standard PCM WAV and re-uploading.",
                )

            with self._lock:
                assert self.audio_scaler is not None
                assert self.audio_model is not None
                scaled_features = self.audio_scaler.transform(mfcc_mean.reshape(1, -1))
                probs = self.audio_model(scaled_features.astype(np.float32), training=False).numpy()[0]
        except ServiceError:
            raise
        except Exception as exc:
            raise ServiceError(
                message=f"Unable to process audio file: {exc}",
                code="AUDIO_PROCESSING_ERROR",
                status_code=400,
                hint="Ensure the file is a valid WAV, MP3, OGG, FLAC, M4A, or WebM recording.",
            ) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        prob_fake = float(probs[0])
        prob_real = float(probs[1])
        predicted_idx = int(np.argmax(probs))
        label = CLASS_NAMES[predicted_idx]
        confidence = round(max(prob_fake, prob_real) * 100, 2)
        analyzed_duration = round(min(3.0, len(audio) / sr), 2)

        return {
            "status": "success",
            "media_type": "audio",
            "prediction": label.upper(),
            "label": label.capitalize(),
            "is_fake": label == "fake",
            "confidence": confidence,
            "probabilities": {
                "fake": round(prob_fake * 100, 2),
                "real": round(prob_real * 100, 2),
            },
            "inference_ms": elapsed_ms,
            "metadata": {
                "filename": safe_name,
                "format": ext.lstrip(".").upper(),
                "sample_rate_hz": sr,
                "analyzed_duration_sec": analyzed_duration,
                "total_duration_sec": round(total_duration, 2),
                "file_size_bytes": len(payload),
                "input_tensor": "40 Mean MFCC Coefficients",
            },
            "telemetry": {
                "rms_energy": round(rms, 4),
                "zero_crossing_rate": round(zcr, 4),
                "spectral_centroid_hz": round(centroid, 1),
                "mfcc_bands": [round(float(v), 3) for v in mfcc_mean],
                "scaled_z_scores": [round(float(v), 3) for v in scaled_features[0]],
            },
            "model_info": {
                "name": "MFCC Acoustic Neural Classifier",
                "architecture": "40 MFCC -> StandardScaler -> Dense(128, 64) + Softmax(2)",
                "benchmark_accuracy": 98.63,
            },
        }
