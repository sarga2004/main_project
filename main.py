# filename: multilingual_video_summarizer.py
import os
import tempfile
import whisper
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import yt_dlp as youtube_dl
import torch
import logging
import asyncio
import subprocess
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict
from googletrans import Translator
import re
import signal
from contextlib import asynccontextmanager
import random
import psutil
from pydantic import BaseModel
import wave
import shutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# Global flag for shutdown
shutdown_event = asyncio.Event()


class VideoProcessRequest(BaseModel):
    translate: bool = True
    summarize: bool = True


# Supported languages for transcription/translation/summarization
SUPPORTED_LANGS = ['en', 'hi', 'ml', 'ta', 'te']
LANG_NAME = {
    'en': 'English',
    'hi': 'Hindi',
    'ml': 'Malayalam',
    'ta': 'Tamil',
    'te': 'Telugu'
}

# Better generic sentence splitter for Indic + common punctuation
def split_sentences_indic(text: str):
    """
    Splits sentences using common sentence terminators including Devanagari danda.
    Works for Latin + many Indic scripts (Hindi, Malayalam, Tamil, Telugu).
    """
    # include ., !, ?, Devanagari danda (। U+0964) and double danda (॥ U+0965)
    sentences = re.split(r'(?<=[\.\!\?।॥])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]
    


def summarize_text(text: str, max_sentences: int = 3, max_chars: int = 500) -> str:
    try:
        sentences = split_sentences_indic(text)
        if len(sentences) > max_sentences:
            summary = ' '.join(sentences[:max_sentences]) + '...'
            return summary[:max_chars] if len(summary) > max_chars else summary
        return text[:max_chars] if len(text) > max_chars else text
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        return (text[:200] + '...') if len(text) > 200 else text


class YouTubeLiveProcessor:
    def __init__(self):
        self.stop_flag = False
        self.sample_rate = 16000
        self.max_retries = 5
        self.current_retries = 0
        self.transcript_buffer = []
        self.summary_buffer = []
        self.final_summaries = {lang: '' for lang in SUPPORTED_LANGS}
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0"
        ]
        self.ffmpeg_process = None
        self.ydl_process = None
        self.active_websocket = None
        self.audio_queue = asyncio.Queue()
        self.socket_timeout = 30
        self.current_url = None
        self.last_audio_time = datetime.now()
        self.connection_active = False
        self.lock = asyncio.Lock()

    def kill_processes(self):
        """Forcefully kill all running processes"""
        try:
            if self.ffmpeg_process:
                try:
                    self.ffmpeg_process.kill()
                except Exception:
                    pass
                self.ffmpeg_process = None
            if self.ydl_process:
                try:
                    self.ydl_process.kill()
                except Exception:
                    pass
                self.ydl_process = None

            for proc in psutil.process_iter(['name']):
                try:
                    if proc.info['name'] in ['ffmpeg', 'yt-dlp', 'yt-dlp.exe', 'ffmpeg.exe']:
                        proc.kill()
                except Exception:
                    continue
        except Exception as e:
            logger.error(f"Error killing processes: {e}")

    async def check_stream_health(self):
        """Check if the stream is still live"""
        try:
            ydl = youtube_dl.YoutubeDL({
                'quiet': True,
                'socket_timeout': 10,
                'user_agent': random.choice(self.user_agents)
            })
            info = await asyncio.to_thread(ydl.extract_info, self.current_url, download=False)
            return info.get('is_live', False)
        except Exception as e:
            logger.error(f"Stream health check failed: {str(e)}")
            return False

    async def pipeline_monitor(self):
        """Monitor the health of the processing pipeline"""
        while self.connection_active and not self.stop_flag and not shutdown_event.is_set():
            async with self.lock:
                # Check process status
                if (self.ffmpeg_process and self.ffmpeg_process.poll() is not None) or \
                   (self.ydl_process and self.ydl_process.poll() is not None):
                    logger.error("Subprocess died unexpectedly")
                    self.kill_processes()
                    break

                # Check for audio stall
                if (datetime.now() - self.last_audio_time).total_seconds() > 60:
                    logger.error("Audio stall detected (no data for 60 seconds)")
                    self.kill_processes()
                    break

            await asyncio.sleep(5)

    async def read_stderr(self, pipe, prefix):
        """Read stderr output with enhanced error handling"""
        error_buffer = []
        loop = asyncio.get_event_loop()
        while self.connection_active and not self.stop_flag:
            try:
                # run blocking readline in thread to avoid blocking loop
                line = await loop.run_in_executor(None, pipe.readline)
                if line:
                    try:
                        decoded = line.decode(errors='ignore').strip()
                    except Exception:
                        decoded = str(line)
                    error_buffer.append(decoded)
                    logger.debug(f"{prefix}: {decoded}")
                else:
                    if error_buffer:
                        logger.error(f"{prefix} ERROR OUTPUT:\n" + "\n".join(error_buffer[-10:]))
                    break
            except Exception as e:
                logger.error(f"Error reading stderr: {str(e)}")
                break

    async def _write_buffer_to_wav(self, buffer_bytes: bytes) -> str:
        """
        Write raw PCM int16 samples (mono, 16kHz) to a temporary WAV file and return the path.
        This ensures Whisper receives a proper WAV file and avoids format ambiguity.
        """
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.close()
        try:
            with wave.open(tmp.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # int16 => 2 bytes
                wf.setframerate(self.sample_rate)
                wf.writeframes(buffer_bytes)
            return tmp.name
        except Exception as e:
            logger.error(f"Failed to write WAV temp file: {e}")
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
            raise

    async def process_stream(self, url: str, websocket: WebSocket, model, forced_language: Optional[str] = None):
        """Process YouTube live stream with buffering and optional forced language"""
        self.current_url = url
        logger.info(f"🚀 Starting stream processing for URL: {url}")

        try:
            # Verify URL and extract stream info (pre-check)
            try:
                ydl = youtube_dl.YoutubeDL({'quiet': True})
                info = await asyncio.to_thread(ydl.extract_info, url, download=False)

                if not info.get('is_live', False):
                    await websocket.send_json({
                        "type": "error",
                        "data": "URL is not a live stream",
                        "timestamp": datetime.now().isoformat()
                    })
                    return

                logger.info(f"📡 Stream title: {info.get('title', 'Unknown')}")
            except Exception as e:
                logger.error(f"❌ URL extraction failed: {str(e)}")
                await websocket.send_json({
                    "type": "error",
                    "data": f"Invalid stream URL: {str(e)}",
                    "timestamp": datetime.now().isoformat()
                })
                return

            retry_count = 0
            detected_language = None

            # Start the external processes only once per outer loop attempt
            while self.connection_active and not self.stop_flag and retry_count < self.max_retries:
                try:
                    user_agent = random.choice(self.user_agents)

                    # Start yt-dlp process (pipe output)
                    yt_dlp_command = [
                        'yt-dlp',
                        '--no-check-certificate',
                        '-f', 'm4a/bestaudio',
                        '--no-part',
                        '--live-from-start',
                        '--socket-timeout', '60',
                        '--retries', '10',
                        '--user-agent', user_agent,
                        '-o', '-',
                        url
                    ]
                    logger.info(f"🔧 Starting yt-dlp: {' '.join(yt_dlp_command)}")

                    self.ydl_process = subprocess.Popen(
                        yt_dlp_command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        stdin=subprocess.DEVNULL,
                        bufsize=0
                    )

                    # Start FFmpeg process to output raw PCM s16le 16kHz mono
                    ffmpeg_cmd = [
                        'ffmpeg',
                        '-i', 'pipe:0',
                        '-f', 's16le',
                        '-acodec', 'pcm_s16le',
                        '-ac', '1',
                        '-ar', str(self.sample_rate),
                        'pipe:1'
                    ]
                    logger.info(f"🎧 Starting FFmpeg: {' '.join(ffmpeg_cmd)}")

                    self.ffmpeg_process = subprocess.Popen(
                        ffmpeg_cmd,
                        stdin=self.ydl_process.stdout,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        bufsize=0
                    )

                    # Start monitoring tasks
                    asyncio.create_task(self.read_stderr(self.ydl_process.stderr, "YT-DLP"))
                    asyncio.create_task(self.read_stderr(self.ffmpeg_process.stderr, "FFMPEG"))
                    asyncio.create_task(self.pipeline_monitor())

                    # Audio processing parameters
                    bytes_per_second = self.sample_rate * 2  # 2 bytes per sample (int16)
                    chunk_size = bytes_per_second * 1  # read 1 second at a time
                    buffer = bytearray()
                    buffer_threshold_bytes = bytes_per_second * 5  # 5 seconds buffer
                    last_status_time = datetime.now()
                    bytes_processed = 0

                    await websocket.send_json({
                        "type": "status",
                        "data": "Pipeline started - waiting for audio",
                        "timestamp": datetime.now().isoformat()
                    })

                    # Main audio read/process loop (buffered)
                    while self.connection_active and not self.stop_flag:
                        # read a chunk
                        audio_data = await asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda: self.ffmpeg_process.stdout.read(chunk_size)
                        )

                        if not audio_data:
                            if self.ffmpeg_process.poll() is not None:
                                logger.info("FFmpeg process ended")
                                break
                            await asyncio.sleep(0.05)
                            continue

                        self.last_audio_time = datetime.now()
                        bytes_processed += len(audio_data)
                        buffer.extend(audio_data)

                        # periodic status every 5s
                        if (datetime.now() - last_status_time).total_seconds() >= 5:
                            logger.info(f"🔊 Audio flow: {bytes_processed/1024:.1f}KB received")
                            last_status_time = datetime.now()
                            bytes_processed = 0

                        # Check if buffer reached threshold to transcribe
                        if len(buffer) >= buffer_threshold_bytes:
                            # Write buffer to a proper WAV file to pass to Whisper
                            try:
                                tmp_wav = await self._write_buffer_to_wav(bytes(buffer))
                            except Exception as e:
                                logger.error(f"Failed to create temp wav: {e}")
                                buffer.clear()
                                continue

                            # Transcribe in thread pool by calling model.transcribe with WAV path
                            try:
                                # use temperature 0.0 and force language if provided
                                transcribe_kwargs = {
                                    "fp16": torch.cuda.is_available(),
                                    "temperature": 0.0
                                }
                                if forced_language:
                                    transcribe_kwargs["language"] = forced_language

                                # Blocking call in executor
                                result = await asyncio.get_event_loop().run_in_executor(
                                    None,
                                    lambda: model.transcribe(tmp_wav, **transcribe_kwargs)
                                )
                            except Exception as e:
                                logger.error(f"Transcription exception: {e}", exc_info=True)
                                result = {}
                            finally:
                                # always try to delete tmp file
                                try:
                                    os.remove(tmp_wav)
                                except Exception:
                                    pass

                            # Update detected language if not forced
                            if not forced_language:
                                lang = result.get('language')
                                if lang:
                                    detected_language = detected_language or lang
                            else:
                                detected_language = forced_language

                            transcript = result.get('text', '').strip()
                            logger.info(f"Whisper result lang={result.get('language')} forced={forced_language} len_text={len(transcript)}")

                            if transcript:
                                try:
                                    await websocket.send_json({
                                        "type": "transcription",
                                        "data": transcript,
                                        "language": detected_language or result.get('language'),
                                        "timestamp": datetime.now().isoformat()
                                    })
                                except Exception as e:
                                    logger.error(f"Failed to send transcription over websocket: {e}")

                                # keep transcript for final summarization
                                self.transcript_buffer.append(transcript)

                            # Clear buffer for next window
                            buffer.clear()

                        # Periodically check stream health (every ~30s)
                        # (we use last_status_time to gate a 30s check)
                        # but ensure not too frequent
                        # (We've already updated last_status_time above)
                        if (datetime.now() - last_status_time).total_seconds() >= 30:
                            if not await self.check_stream_health():
                                logger.warning("Stream is no longer live according to health check")
                                break

                    # if loop ended but we were not asked to stop, attempt to retry
                    if self.connection_active and not self.stop_flag:
                        logger.warning(f"⚠️ Pipeline ended unexpectedly (attempt {retry_count + 1}/{self.max_retries})")
                        retry_count += 1
                        await asyncio.sleep(5 * (retry_count + 1))
                        continue

                except Exception as e:
                    logger.error(f"Processing error: {str(e)}", exc_info=True)
                    retry_count += 1
                    await asyncio.sleep(5 * (retry_count + 1))
                    continue

                finally:
                    # cleanup processes for this attempt
                    self.kill_processes()

            # After streaming / when connection ends, produce final summary if transcripts exist
            if self.transcript_buffer and self.connection_active:
                combined_text = " ".join(self.transcript_buffer)
                summaries = await self.generate_multilingual_summaries(combined_text, detected_language)
                try:
                    await websocket.send_json({
                        "type": "final_summary",
                        "data": summaries,
                        "timestamp": datetime.now().isoformat()
                    })
                except Exception as e:
                    logger.error(f"Error sending final summary: {str(e)}")

        except Exception as e:
            logger.error(f"🚨 Critical error in stream processing: {str(e)}", exc_info=True)
            if self.connection_active:
                try:
                    await websocket.send_json({
                        "type": "error",
                        "data": f"Processing failed: {str(e)}",
                        "timestamp": datetime.now().isoformat()
                    })
                except Exception as ex:
                    logger.error(f"Error sending error message: {ex}")

        finally:
            self.stop_flag = True
            self.kill_processes()
            logger.info("🛑 Stream processing stopped")

    async def generate_multilingual_summaries(self, text: str, source_lang: Optional[str]) -> Dict[str, str]:
        """Generate summaries in English, Hindi, Malayalam, Tamil, and Telugu"""

        translator = app.state.translator
        summaries = {}

        # Whisper may output language codes like 'hi' or 'ml'; default to 'en' if unknown
        if not source_lang or source_lang not in SUPPORTED_LANGS:
            source_lang = 'en'

        try:
            summaries[source_lang] = summarize_text(text)

            target_langs = [l for l in SUPPORTED_LANGS if l != source_lang]
            if source_lang in target_langs:
                target_langs.remove(source_lang)

            for lang in target_langs:
                try:
                    # run translation in thread to avoid blocking
                    src_arg = source_lang if source_lang else 'auto'
                    translated = await asyncio.to_thread(translator.translate, text, src=src_arg, dest=lang)
                    summaries[lang] = summarize_text(translated.text)
                except Exception as e:
                    logger.error(f"Translation to {lang} failed: {str(e)}")
                    summaries[lang] = "Translation unavailable"

        except Exception as e:
            logger.error(f"Error generating summaries: {str(e)}")
            fallback = summarize_text(text)
            summaries = {lang: fallback for lang in SUPPORTED_LANGS}

        return summaries


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown"""
    logger.info("Starting up...")

    # Initialize Whisper model with Indian language support
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading Whisper model on device: {device}")
    # load model onto device; whisper library takes device argument
    model = whisper.load_model("small", device="cpu")

    # Initialize translator
    translator = Translator(service_urls=['translate.google.com'])

    # Store in app state
    app.state.model = model
    app.state.translator = translator
    app.state.processor = YouTubeLiveProcessor()

    yield

    # Shutdown cleanup
    logger.info("Shutting down...")
    shutdown_event.set()


app = FastAPI(
    title="Multilingual Video Summarizer API",
    description="API for processing videos and live streams",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)


@app.get("/")
async def health_check():
    status = {
        "status": "running",
        "message": "Multilingual Video Summarizer API is operational",
        "supported_languages": SUPPORTED_LANGS,   # ['en','hi','ml','ta','te']
        "supported_language_names": LANG_NAME,
        "translation_available": True,
        "max_video_duration": "10 minutes"
    }
    return status


def get_video_duration(video_path: str) -> float:
    try:
        result = subprocess.run([
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if result.returncode == 0 and result.stdout:
            return float(result.stdout.strip())
        else:
            raise ValueError("Could not determine video duration")
    except Exception as e:
        logger.error(f"Error getting video duration: {str(e)}")
        raise ValueError("Could not determine video duration")


async def process_video_file(
    video_path: str,
    model,
    translator,
    translate: bool = True,
    summarize: bool = True,
    language: Optional[str] = None
):
    PROCESS_TIMEOUT = 300
    AUDIO_EXTRACTION_TIMEOUT = 120
    TRANSCRIPTION_TIMEOUT = 180

    temp_audio = None
    try:
        logger.info(f"Processing video: {video_path}")
        if not os.path.exists(video_path):
            raise ValueError("Video file not found")
        
        import time
        t0 = time.time()

        logger.info("Checking video duration...")
        duration = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: get_video_duration(video_path)
        )
        if duration > 600:
            raise ValueError("Video exceeds 10 minute limit")
        logger.info(f"Video duration is {duration:.2f} seconds.")

        temp_audio = Path(tempfile.gettempdir()) / f"audio_{datetime.now().timestamp()}.wav"

        logger.info("Starting audio extraction with FFmpeg...")
        # extract audio as 16kHz mono PCM WAV - use check=True so it raises on errors
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: subprocess.run(
                [
                    "ffmpeg", "-y", "-i", video_path,
                    "-ac", "1", "-ar", str(16000),
                    "-acodec", "pcm_s16le",
                    "-f", "wav", "-vn",
                    str(temp_audio)
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
        )
        
        t1 = time.time()

        logger.info("FFmpeg subprocess completed.")
        if not temp_audio.exists() or os.path.getsize(temp_audio) == 0:
            raise ValueError("Extracted audio file is empty")
        logger.info("Audio file validated.")

        logger.info("Starting transcription...")
        # explicit kwargs: set language if provided; fp16 only if GPU exists
        transcribe_kwargs = {"fp16": torch.cuda.is_available(), "temperature": 0.0}
        if language:
            transcribe_kwargs["language"] = language

        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: model.transcribe(str(temp_audio), **transcribe_kwargs)
        )

        t2 = time.time()
        print(f"ffmpeg took {t1-t0:.2f}s, whisper took {t2-t1:.2f}s, total {t2-t0:.2f}s")

        transcript = result.get('text', '').strip()
        detected_language = result.get('language', None)
        if detected_language :
            detected_language = detected_language.split('-')[0]


        if not transcript or detected_language not in SUPPORTED_LANGS:
            # if we got a transcript but language code isn't in our set, still allow but give warning
            logger.warning(f"Transcription produced text but detected language: {detected_language}")
            # Don't fail outright; continue and provide translations if possible

        logger.info(f"Transcription complete. Detected language: {detected_language}")

        response = {
            "transcript": transcript,
            "language": detected_language,
            "success": True
        }

        if translate:
            response['translations'] = {}
            target_languages = SUPPORTED_LANGS.copy()
            for lang in target_languages:
                if detected_language and lang == detected_language:
                    response['translations'][lang] = transcript
                    continue
                try:
                    src_arg = detected_language if detected_language else 'auto'
                    translated_text = await asyncio.to_thread(translator.translate, transcript, src=src_arg or 'auto', dest=lang)
                    response['translations'][lang] = translated_text.text
                    logger.info(f"Translation to {lang} complete.")
                except Exception as e:
                    logger.warning(f"Translation to {lang} failed: {str(e)}")
                    response['translations'][lang] = 'Translation unavailable'
        else:

            key = detected_language if detected_language else 'en'
            response['translations'] = {key: transcript}

        if summarize:
            response['summaries'] = {}
            for lang, text in response.get('translations', {}).items():
                response['summaries'][lang] = summarize_text(text)

            logger.info("Summaries complete.")

        return response

    except Exception as e:
        logger.error(f"Processing failed: {str(e)}")
        if isinstance(e, ValueError):
            raise HTTPException(status_code=400, detail=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Video processing error: {str(e)}"
        )
    finally:
        if temp_audio and temp_audio.exists():
            try:
                os.remove(temp_audio)
                logger.info(f"Deleted temp audio file: {temp_audio}")
            except Exception as e:
                logger.warning(f"Failed to delete temp audio file {temp_audio}: {e}")


@app.post("/upload/")
async def upload_video(
    file: UploadFile = File(...),
    translate: bool = True,
    summarize: bool = True,
    language: Optional[str] = None
):
    try:
        temp_dir = Path(tempfile.gettempdir()) / "video_uploads"
        temp_dir.mkdir(exist_ok=True)

        temp_video = temp_dir / f"upload_{datetime.now().timestamp()}{Path(file.filename).suffix}"
        with open(temp_video, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        try:
            result = await asyncio.wait_for(
                process_video_file(
                    str(temp_video),
                    app.state.model,
                    app.state.translator,
                    translate,
                    summarize,
                    language
                ),
                timeout=600
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Processing timed out after 10 minutes")

        try:
            os.remove(temp_video)
        except Exception:
            pass

        return result
    except Exception as e:
        logger.error(f"Video upload error: {str(e)}")
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(
            status_code=500,
            detail=str(e) if str(e) else "An unknown error occurred during processing"
        )


@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for live stream processing"""
    await websocket.accept()
    processor = app.state.processor

    try:
        async with processor.lock:
            # ensure no other processor is active
            processor.stop_flag = True
            processor.kill_processes()
            while processor.active_websocket is not None:
                await asyncio.sleep(0.1)

            processor.stop_flag = False
            processor.current_retries = 0
            processor.transcript_buffer = []
            processor.summary_buffer = []
            processor.final_summaries = {lang: '' for lang in SUPPORTED_LANGS}
            processor.active_websocket = websocket
            processor.connection_active = True

        while processor.connection_active:
            try:
                data = await asyncio.wait_for(websocket.receive_json(), timeout=300)

                if data.get('action') == 'stop':
                    async with processor.lock:
                        processor.stop_flag = True
                        processor.connection_active = False
                    try:
                        await websocket.send_json({
                            "type": "stopped",
                            "data": "Processing stopped",
                            "timestamp": datetime.now().isoformat()
                        })
                    except Exception:
                        pass
                    break

                url = data.get('url')
                if not url:
                    await websocket.send_json({"type": "error", "data": "URL required"})
                    continue

                if "youtube.com" not in url and "youtu.be" not in url:
                    await websocket.send_json({"type": "error", "data": "Only YouTube URLs supported"})
                    continue

                lang = data.get('language')  # optional forced language

                # pass forced language (can be None)
                await processor.process_stream(url, websocket, app.state.model, forced_language=lang)

            except asyncio.TimeoutError:
                logger.warning("WebSocket timeout, reconnecting...")
                continue
            except WebSocketDisconnect:
                logger.info("Client disconnected")
                break
            except Exception as e:
                logger.error(f"WebSocket error: {str(e)}")
                try:
                    await websocket.send_json({
                        "type": "error",
                        "data": str(e)
                    })
                except Exception:
                    pass
                break

    finally:
        async with processor.lock:
            processor.stop_flag = True
            processor.connection_active = False
            processor.kill_processes()
            processor.active_websocket = None
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    signal.signal(signal.SIGINT, lambda s, f: shutdown_event.set())
    signal.signal(signal.SIGTERM, lambda s, f: shutdown_event.set())

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        timeout_keep_alive=300,
        ws_ping_interval=20,
        ws_ping_timeout=20
    )
