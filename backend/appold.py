import os
import json
import asyncio
import threading
import queue
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import speech_v1p1beta1 as speech
from google.oauth2 import service_account
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Speech-to-Text API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Google Cloud Speech client
def get_speech_client():
    """Initialize Speech client with service account credentials"""
    try:
        credentials_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
        if not credentials_path or not os.path.exists(credentials_path):
            raise ValueError("GOOGLE_APPLICATION_CREDENTIALS not set or file not found")
        
        credentials = service_account.Credentials.from_service_account_file(
            credentials_path
        )
        return speech.SpeechClient(credentials=credentials)
    except Exception as e:
        logger.error(f"Failed to initialize Speech client: {e}")
        raise

# Global client instance
try:
    speech_client = get_speech_client()
    logger.info("Speech client initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize speech client: {e}")
    speech_client = None

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "service": "Speech-to-Text API",
        "client_ready": speech_client is not None
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    if speech_client is None:
        raise HTTPException(status_code=503, detail="Speech client not initialized")
    return {"status": "healthy", "speech_api": "connected"}

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """
    WebSocket endpoint for streaming speech recognition.
    Supports English, Tamil, and Sinhala with automatic language detection.
    """
    await websocket.accept()
    logger.info("WebSocket connection established")
    
    if speech_client is None:
        await websocket.send_json({
            "error": "Speech API not initialized. Check server logs."
        })
        await websocket.close()
        return
    
    # Configuration
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="en-US",
        alternative_language_codes=["ta-IN", "si-LK"],
        enable_automatic_punctuation=True,
        model="default",
        use_enhanced=True,
    )
    
    streaming_config = speech.StreamingRecognitionConfig(
        config=config,
        interim_results=True,
    )
    
    # Thread-safe queues
    audio_in_queue = queue.Queue()
    text_out_queue = queue.Queue()
    stop_event = threading.Event()
    
    def recognition_thread():
        """Run speech recognition in a separate thread"""
        def request_generator():
            # Don't send config here - it's passed as a parameter to streaming_recognize
            # Just send audio chunks
            while not stop_event.is_set():
                try:
                    chunk = audio_in_queue.get(timeout=0.5)
                    if chunk is None:
                        logger.info("Stop signal in generator")
                        break
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)
                except queue.Empty:
                    continue
        
        try:
            logger.info("Starting streaming recognition...")
            # The config is passed here, not in the generator
            responses = speech_client.streaming_recognize(
                streaming_config, request_generator()
            )
            logger.info("Config sent to Google API")
            
            for response in responses:
                if stop_event.is_set():
                    break
                
                if not response.results:
                    continue
                
                for result in response.results:
                    if not result.alternatives:
                        continue
                    
                    alternative = result.alternatives[0]
                    detected_language = getattr(result, 'language_code', 'unknown')
                    
                    # Put result in output queue
                    text_out_queue.put({
                        "transcript": alternative.transcript,
                        "confidence": alternative.confidence,
                        "is_final": result.is_final,
                        "language": detected_language,
                        "stability": getattr(result, 'stability', None)
                    })
                    
                    logger.info(f"Transcribed: {alternative.transcript[:30]}...")
            
            logger.info("Recognition stream ended")
        
        except Exception as e:
            logger.error(f"Recognition thread error: {e}")
            text_out_queue.put({"error": str(e), "type": "transcription_error"})
        finally:
            text_out_queue.put(None)  # Signal completion
    
    # Start recognition thread
    recog_thread = threading.Thread(target=recognition_thread, daemon=True)
    recog_thread.start()
    
    async def receive_audio():
        """Receive audio from WebSocket"""
        try:
            while not stop_event.is_set():
                data = await websocket.receive()
                
                if "bytes" in data:
                    audio_in_queue.put(data["bytes"])
                elif "text" in data:
                    message = json.loads(data["text"])
                    if message.get("type") == "stop":
                        logger.info("Stop requested")
                        audio_in_queue.put(None)
                        stop_event.set()
                        break
        except WebSocketDisconnect:
            logger.info("WebSocket disconnected")
            stop_event.set()
            audio_in_queue.put(None)
        except Exception as e:
            logger.error(f"Receive error: {e}")
            stop_event.set()
            audio_in_queue.put(None)
    
    async def send_transcripts():
        """Send transcripts to WebSocket"""
        try:
            while not stop_event.is_set():
                try:
                    # Check queue with timeout
                    result = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: text_out_queue.get(timeout=0.5)
                    )
                    
                    if result is None:  # Completion signal
                        break
                    
                    await websocket.send_json(result)
                
                except queue.Empty:
                    continue
        except Exception as e:
            logger.error(f"Send error: {e}")
    
    # Run both tasks
    receiver_task = asyncio.create_task(receive_audio())
    sender_task = asyncio.create_task(send_transcripts())
    
    try:
        await asyncio.gather(receiver_task, sender_task, return_exceptions=True)
    finally:
        stop_event.set()
        audio_in_queue.put(None)
        
        # Wait for recognition thread to finish
        recog_thread.join(timeout=2)
        
        try:
            await websocket.close()
        except:
            pass
        
        logger.info("WebSocket connection closed")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
