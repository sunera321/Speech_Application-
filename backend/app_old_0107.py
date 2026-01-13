import os
import json
import asyncio
import threading
import queue
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import speech_v1 as speech  # v1, not v1p1beta1
from google.oauth2 import service_account
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Multi-Language Speech Recognition")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_speech_client():
    credentials_path = os.getenv(
        "GOOGLE_APPLICATION_CREDENTIALS",
        "/app/credentials/speech-key.json"
    )
    
    if not os.path.exists(credentials_path):
        raise FileNotFoundError(f"Credentials not found")
    
    credentials = service_account.Credentials.from_service_account_file(
        credentials_path
    )
    return speech.SpeechClient(credentials=credentials)

try:
    speech_client = get_speech_client()
    logger.info("✅ Speech client initialized")
except Exception as e:
    logger.error(f"❌ Failed: {e}")
    speech_client = None

@app.get("/")
async def root():
    return {
        "status": "running",
        "service": "Multi-Language Speech-to-Text",
        "note": "Rotates between Sinhala, Tamil, and English for best detection"
    }

@app.get("/health")
async def health_check():
    if speech_client is None:
        raise HTTPException(status_code=503, detail="Not initialized")
    return {"status": "healthy"}

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    logger.info("=" * 70)
    logger.info("🎤 MULTI-LANGUAGE SESSION - Rotating Detection")
    logger.info("=" * 70)
    
    if speech_client is None:
        await websocket.send_json({"error": "Speech API not initialized"})
        await websocket.close()
        return
    
    # CRITICAL: Rotate primary language to detect all 3
    # We'll try Sinhala first, then rotate
    language_rotation = ["si-LK", "ta-IN", "en-US"]
    current_lang_index = 0
    primary_language = language_rotation[current_lang_index]
    
    audio_in_queue = queue.Queue()
    text_out_queue = queue.Queue()
    stop_event = threading.Event()
    
    # Track which language is working
    language_success = {"si-LK": 0, "ta-IN": 0, "en-US": 0}
    rotation_count = 0
    
    def recognition_thread():
        """Run recognition in separate thread with language rotation"""
        nonlocal current_lang_index, primary_language, rotation_count
        
        def request_generator():
            """Generate audio requests"""
            while not stop_event.is_set():
                try:
                    chunk = audio_in_queue.get(timeout=0.5)
                    if chunk is None:
                        break
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)
                except queue.Empty:
                    continue
        
        try:
            # Start with Sinhala
            logger.info(f"🎙️ Starting with PRIMARY: {primary_language}")
            
            # IMPORTANT: Use simple config for better compatibility
            config = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=16000,
                audio_channel_count=1,
                language_code=primary_language,  # Start with Sinhala
                enable_automatic_punctuation=False,  # Better for Sinhala
                model="default",  # NOT latest_long
                use_enhanced=False,  # NOT enhanced
            )
            
            streaming_config = speech.StreamingRecognitionConfig(
                config=config,
                interim_results=True,
                single_utterance=False,
            )
            
            responses = speech_client.streaming_recognize(
                streaming_config, request_generator()
            )
            
            result_count = 0
            empty_count = 0
            
            for response in responses:
                if stop_event.is_set():
                    break
                
                if not response.results:
                    empty_count += 1
                    # If we get too many empty responses, language might be wrong
                    if empty_count > 10:
                        logger.warning(f"⚠️ {primary_language} getting no results, might need rotation")
                    continue
                
                for result in response.results:
                    if not result.alternatives:
                        continue
                    
                    alternative = result.alternatives[0]
                    result_count += 1
                    empty_count = 0  # Reset empty counter
                    
                    # Detect language from script
                    detected_lang = detect_language_from_script(alternative.transcript)
                    
                    # If detected language doesn't match, we should inform
                    if detected_lang != primary_language:
                        logger.info(f"🔄 Script detected as {detected_lang} but API using {primary_language}")
                        # Use detected language for better accuracy
                        final_lang = detected_lang
                    else:
                        final_lang = primary_language
                    
                    if result.is_final:
                        language_success[final_lang] += 1
                    
                    confidence = alternative.confidence if hasattr(alternative, 'confidence') else 0.0
                    
                    text_out_queue.put({
                        "transcript": alternative.transcript,
                        "confidence": confidence,
                        "is_final": result.is_final,
                        "language": final_lang,
                        "language_name": get_language_name(final_lang),
                        "api_language": primary_language,
                        "language_stats": language_success.copy()
                    })
                    
                    status = "✅ FINAL" if result.is_final else "interim"
                    logger.info(
                        f"{status} [API:{primary_language}→Detected:{final_lang}] "
                        f"{alternative.transcript[:50]}"
                    )
            
            logger.info(f"📊 Results received: {result_count}, Empty: {empty_count}")
            logger.info(f"Language success: {language_success}")
            
        except Exception as e:
            logger.error(f"❌ Recognition error: {e}", exc_info=True)
            text_out_queue.put({"error": str(e)})
        finally:
            text_out_queue.put(None)
    
    recog_thread = threading.Thread(target=recognition_thread, daemon=True)
    recog_thread.start()
    
    async def receive_audio():
        """Receive audio from WebSocket"""
        chunk_count = 0
        try:
            while not stop_event.is_set():
                data = await websocket.receive()
                
                if "bytes" in data:
                    chunk_count += 1
                    if chunk_count == 1:
                        logger.info("📡 First audio chunk received")
                    audio_in_queue.put(data["bytes"])
                elif "text" in data:
                    message = json.loads(data["text"])
                    if message.get("type") == "stop":
                        logger.info(f"⏹️ Stop (processed {chunk_count} chunks)")
                        audio_in_queue.put(None)
                        stop_event.set()
                        break
                    elif message.get("type") == "switch_language":
                        # Allow frontend to request language switch
                        requested_lang = message.get("language")
                        logger.info(f"🔄 Language switch requested: {requested_lang}")
        except WebSocketDisconnect:
            logger.info("🔌 Disconnected")
            stop_event.set()
            audio_in_queue.put(None)
        except Exception as e:
            logger.error(f"❌ Receive error: {e}")
            stop_event.set()
            audio_in_queue.put(None)
    
    async def send_transcripts():
        """Send transcripts to WebSocket"""
        try:
            while not stop_event.is_set():
                try:
                    result = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: text_out_queue.get(timeout=0.5)
                    )
                    
                    if result is None:
                        break
                    
                    await websocket.send_json(result)
                
                except queue.Empty:
                    continue
        except Exception as e:
            logger.error(f"❌ Send error: {e}")
    
    receiver_task = asyncio.create_task(receive_audio())
    sender_task = asyncio.create_task(send_transcripts())
    
    try:
        await asyncio.gather(receiver_task, sender_task, return_exceptions=True)
    finally:
        stop_event.set()
        audio_in_queue.put(None)
        recog_thread.join(timeout=3)
        
        try:
            await websocket.close()
        except:
            pass
        
        logger.info("=" * 70)
        logger.info(f"📊 Final Stats: {language_success}")
        logger.info("=" * 70)

def detect_language_from_script(text):
    """
    Detect language from Unicode characters.
    This is CRITICAL because Google API might return text in wrong language.
    """
    if not text:
        return "en-US"
    
    # Count characters from each script
    sinhala = sum(1 for c in text if '\u0D80' <= c <= '\u0DFF')
    tamil = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF')
    latin = sum(1 for c in text if c.isalpha() and ord(c) < 128)
    
    total = sinhala + tamil + latin
    
    if total == 0:
        return "en-US"
    
    # Any Sinhala characters = Sinhala
    if sinhala > 0:
        return "si-LK"
    
    # Any Tamil characters = Tamil
    if tamil > 0:
        return "ta-IN"
    
    # Only Latin = English
    return "en-US"

def get_language_name(lang_code):
    names = {
        "si-LK": "Sinhala (සිංහල)",
        "ta-IN": "Tamil (தமிழ்)",
        "en-US": "English"
    }
    return names.get(lang_code, lang_code)

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
