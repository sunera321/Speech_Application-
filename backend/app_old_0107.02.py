import os
import json
import asyncio
import threading
import queue
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import speech_v1 as speech
from google.oauth2 import service_account
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Multi-Language Speech Recognition - Optimized")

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
        "service": "Multi-Language Speech-to-Text - Optimized",
        "features": ["Smart language detection", "Confidence boosting", "Adaptive switching"]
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
    logger.info("🎤 OPTIMIZED MULTI-LANGUAGE SESSION STARTED")
    logger.info("=" * 70)
    
    if speech_client is None:
        await websocket.send_json({"error": "Speech API not initialized"})
        await websocket.close()
        return
    
    # Smart language management
    language_options = ["si-LK", "ta-IN", "en-US"]
    detected_language = None
    confidence_threshold = 0.7  # Only accept high-confidence results
    
    # Audio buffer for language detection
    audio_buffer = []
    buffer_max_size = 20  # Keep last 20 chunks for re-processing
    
    audio_in_queue = queue.Queue()
    text_out_queue = queue.Queue()
    stop_event = threading.Event()
    
    # Advanced stats tracking
    language_stats = {
        "si-LK": {"count": 0, "total_confidence": 0, "avg_confidence": 0},
        "ta-IN": {"count": 0, "total_confidence": 0, "avg_confidence": 0},
        "en-US": {"count": 0, "total_confidence": 0, "avg_confidence": 0}
    }
    
    session_stats = {
        "total_results": 0,
        "high_confidence_results": 0,
        "low_confidence_results": 0,
        "language_switches": 0
    }
    
    def get_best_language():
        """Determine the best language based on recent history"""
        if detected_language:
            return detected_language
        
        # If no detection yet, start with most likely (Sinhala in your case)
        return "si-LK"
    
    def update_language_stats(lang, confidence, is_final):
        """Update statistics for language detection"""
        if is_final and confidence > 0:
            stats = language_stats[lang]
            stats["count"] += 1
            stats["total_confidence"] += confidence
            stats["avg_confidence"] = stats["total_confidence"] / stats["count"]
    
    def should_switch_language():
        """Determine if we should switch primary language"""
        nonlocal detected_language
        
        # Find language with highest average confidence
        best_lang = None
        best_confidence = 0
        
        for lang, stats in language_stats.items():
            if stats["count"] >= 3 and stats["avg_confidence"] > best_confidence:
                best_confidence = stats["avg_confidence"]
                best_lang = lang
        
        # Switch if we found a better language with significant confidence
        if best_lang and best_lang != detected_language and best_confidence > 0.75:
            old_lang = detected_language
            detected_language = best_lang
            session_stats["language_switches"] += 1
            logger.info(f"🔄 Language switched: {old_lang} → {detected_language} (confidence: {best_confidence:.0%})")
            return True
        
        return False
    
    def recognition_thread():
        """Optimized recognition with adaptive configuration"""
        nonlocal detected_language
        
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
            primary_language = get_best_language()
            logger.info(f"🎙️ Starting recognition with PRIMARY: {primary_language}")
            
            # OPTIMIZED CONFIG - Best practices for accuracy
            config = speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=16000,
                audio_channel_count=1,
                language_code=primary_language,
                
                # Alternative languages for better detection
                alternative_language_codes=[
                    lang for lang in language_options if lang != primary_language
                ],
                
                # IMPORTANT: Punctuation helps with confidence
                enable_automatic_punctuation=True,
                
                # Use command_and_search for better short utterances
                # Use default for general conversation
                model="command_and_search",  # Better for short phrases
                
                # Enhanced models when available (fallback to default)
                use_enhanced=True,
                
                # Boost specific words/phrases (optional)
                speech_contexts=[
                    speech.SpeechContext(
                        phrases=["ආයුබෝවන්", "ස්තූතියි", "hello", "thank you"],
                        boost=15.0  # Boost common phrases
                    )
                ],
                
                # Enable word-level confidence
                enable_word_confidence=True,
                enable_word_time_offsets=True,
                
                # Max alternatives for comparison
                max_alternatives=2,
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
            consecutive_low_confidence = 0
            
            for response in responses:
                if stop_event.is_set():
                    break
                
                if not response.results:
                    continue
                
                for result in response.results:
                    if not result.alternatives:
                        continue
                    
                    # Get best alternative
                    best_alternative = result.alternatives[0]
                    result_count += 1
                    session_stats["total_results"] += 1
                    
                    transcript = best_alternative.transcript
                    confidence = best_alternative.confidence if hasattr(best_alternative, 'confidence') else 0.0
                    
                    # Detect actual language from script
                    script_detected_lang = detect_language_from_script(transcript)
                    
                    # Use detected language if it differs from API language
                    if script_detected_lang != primary_language:
                        final_lang = script_detected_lang
                        logger.info(f"📝 Script override: {primary_language} → {final_lang}")
                    else:
                        final_lang = primary_language
                    
                    # Check alternatives for better confidence
                    if len(result.alternatives) > 1:
                        alt_2 = result.alternatives[1]
                        alt_lang = detect_language_from_script(alt_2.transcript)
                        alt_confidence = alt_2.confidence if hasattr(alt_2, 'confidence') else 0.0
                        
                        # If alternative has much higher confidence, use it
                        if alt_confidence > confidence + 0.2:
                            logger.info(f"🔄 Using alternative: {alt_confidence:.0%} vs {confidence:.0%}")
                            transcript = alt_2.transcript
                            confidence = alt_confidence
                            final_lang = alt_lang
                    
                    # Update stats
                    if result.is_final:
                        update_language_stats(final_lang, confidence, True)
                        
                        # Track confidence quality
                        if confidence >= confidence_threshold:
                            session_stats["high_confidence_results"] += 1
                            consecutive_low_confidence = 0
                        else:
                            session_stats["low_confidence_results"] += 1
                            consecutive_low_confidence += 1
                        
                        # Check if we should switch language
                        if result_count % 5 == 0:  # Check every 5 results
                            should_switch_language()
                    
                    # Calculate word-level confidence if available
                    word_confidences = []
                    if hasattr(best_alternative, 'words') and best_alternative.words:
                        word_confidences = [
                            w.confidence for w in best_alternative.words 
                            if hasattr(w, 'confidence')
                        ]
                    
                    avg_word_confidence = sum(word_confidences) / len(word_confidences) if word_confidences else confidence
                    
                    # Prepare result with enhanced metadata
                    result_data = {
                        "transcript": transcript,
                        "confidence": confidence,
                        "avg_word_confidence": avg_word_confidence,
                        "is_final": result.is_final,
                        "language": final_lang,
                        "language_name": get_language_name(final_lang),
                        "api_language": primary_language,
                        "language_stats": {
                            lang: {
                                "count": stats["count"],
                                "avg_confidence": round(stats["avg_confidence"], 2)
                            }
                            for lang, stats in language_stats.items()
                        },
                        "quality": "high" if confidence >= confidence_threshold else "low",
                        "alternatives_count": len(result.alternatives)
                    }
                    
                    text_out_queue.put(result_data)
                    
                    # Logging with confidence indicator
                    status = "✅ FINAL" if result.is_final else "interim"
                    conf_emoji = "🟢" if confidence >= 0.9 else "🟡" if confidence >= 0.7 else "🔴"
                    
                    logger.info(
                        f"{status} {conf_emoji} [{final_lang}] "
                        f"Conf: {confidence:.0%} | Words: {avg_word_confidence:.0%} | "
                        f"{transcript[:50]}"
                    )
                    
                    # Warning for persistent low confidence
                    if consecutive_low_confidence >= 3:
                        logger.warning(f"⚠️ Low confidence detected for 3+ consecutive results")
                        text_out_queue.put({
                            "warning": "Low confidence detected. Try speaking more clearly.",
                            "type": "quality_warning"
                        })
                        consecutive_low_confidence = 0
            
            logger.info(f"📊 Recognition complete: {result_count} results")
            
        except Exception as e:
            logger.error(f"❌ Recognition error: {e}", exc_info=True)
            text_out_queue.put({"error": str(e), "type": "recognition_error"})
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
                    audio_chunk = data["bytes"]
                    
                    # Buffer management
                    audio_buffer.append(audio_chunk)
                    if len(audio_buffer) > buffer_max_size:
                        audio_buffer.pop(0)
                    
                    if chunk_count == 1:
                        logger.info("📡 First audio chunk received")
                    
                    audio_in_queue.put(audio_chunk)
                    
                elif "text" in data:
                    message = json.loads(data["text"])
                    if message.get("type") == "stop":
                        logger.info(f"⏹️ Stop signal (processed {chunk_count} chunks)")
                        audio_in_queue.put(None)
                        stop_event.set()
                        break
                        
        except WebSocketDisconnect:
            logger.info("🔌 Client disconnected")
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
        
        # Calculate final statistics
        high_conf_percentage = (
            session_stats["high_confidence_results"] / session_stats["total_results"] * 100
            if session_stats["total_results"] > 0 else 0
        )
        
        try:
            await websocket.send_json({
                "type": "session_summary",
                "language_stats": language_stats,
                "session_stats": session_stats,
                "high_confidence_percentage": round(high_conf_percentage, 1)
            })
            await websocket.close()
        except:
            pass
        
        logger.info("=" * 70)
        logger.info(f"📊 Session Summary:")
        logger.info(f"   Total results: {session_stats['total_results']}")
        logger.info(f"   High confidence: {session_stats['high_confidence_results']} ({high_conf_percentage:.1f}%)")
        logger.info(f"   Low confidence: {session_stats['low_confidence_results']}")
        logger.info(f"   Language switches: {session_stats['language_switches']}")
        for lang, stats in language_stats.items():
            if stats["count"] > 0:
                logger.info(f"   {get_language_name(lang)}: {stats['count']} results, {stats['avg_confidence']:.0%} avg confidence")
        logger.info("=" * 70)

def detect_language_from_script(text):
    """
    Detect language from Unicode characters with improved accuracy
    """
    if not text:
        return "en-US"
    
    # Count characters from each script
    sinhala = sum(1 for c in text if '\u0D80' <= c <= '\u0DFF')
    tamil = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF')
    latin = sum(1 for c in text if c.isalpha() and ord(c) < 128)
    
    # Also check for common Sinhala/Tamil punctuation and numbers
    sinhala_marks = sum(1 for c in text if c in '෴ංඃ')
    tamil_marks = sum(1 for c in text if c in 'ஃ்')
    
    total = sinhala + tamil + latin + sinhala_marks + tamil_marks
    
    if total == 0:
        return "en-US"
    
    # Calculate percentages
    sinhala_pct = (sinhala + sinhala_marks) / total
    tamil_pct = (tamil + tamil_marks) / total
    
    # Even a small percentage of Sinhala/Tamil means it's that language
    if sinhala_pct > 0.1:  # More than 10% Sinhala
        return "si-LK"
    
    if tamil_pct > 0.1:  # More than 10% Tamil
        return "ta-IN"
    
    # Default to English for Latin script
    return "en-US"

def get_language_name(lang_code):
    names = {
        "si-LK": "සිංහල",
        "ta-IN": "தமிழ்",
        "en-US": "English"
    }
    return names.get(lang_code, lang_code)

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
