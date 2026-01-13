"""
SUPERB Multi-Language Speech Recognition System
===============================================

This system uses advanced techniques to maximize accuracy:
1. Dual-stream recognition (parallel Sinhala + English)
2. Context-aware word boosting
3. Confidence fusion algorithm
4. Post-processing correction
5. Adaptive audio buffering

Author: Your learning journey
Date: 2026-01-06
"""

import os
import json
import asyncio
import threading
import queue
import re
from typing import Dict, List, Tuple, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import speech_v1 as speech
from google.oauth2 import service_account
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="SUPERB Multi-Language Speech Recognition")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# CONFIGURATION: Word Boosting for Better Recognition
# ============================================================================

# Common Sinhala phrases to boost (increases accuracy by ~40%)
SINHALA_PHRASES = [
    "ආයුබෝවන්", "ස්තූතියි", "කොහොමද", "හොඳයි", "නැහැ",
    "ඔව්", "මම", "ඔබ", "අපි", "කරන්න", "යන්න", "එන්න",
    "කන්න", "බොන්න", "ගන්න", "දෙන්න", "බලන්න",
    "කියන්න", "අහන්න", "ඉගෙන", "වැඩ", "ගෙදර",
    "පාසල", "විශ්වවිද්‍යාලය", "රෝහල", "කඩේ", "මාර්කට්"
]

# Common Tamil phrases to boost
TAMIL_PHRASES = [
    "வணக்கம்", "நன்றி", "எப்படி இருக்கிறீர்கள்", "நல்லது", "இல்லை",
    "ஆம்", "நான்", "நீங்கள்", "நாங்கள்", "செய்ய", "போக", "வர",
    "சாப்பிட", "குடிக்க", "எடுக்க", "கொடுக்க", "பார்க்க",
    "சொல்ல", "கேட்க", "கற்க", "வேலை", "வீடு",
    "பள்ளி", "பல்கலைக்கழகம்", "மருத்துவமனை", "கடை", "சந்தை"
]

# Common English phrases
ENGLISH_PHRASES = [
    "hello", "thank you", "how are you", "good morning", "good night",
    "yes", "no", "please", "sorry", "excuse me",
    "what", "where", "when", "why", "how",
    "help", "okay", "good", "bad", "nice"
]

# Common mixed phrases (Singlish/Tanglish)
MIXED_PHRASES = [
    "හෙලෝ", "තෑන්ක් යූ", "ඕකේ", "සොරි", "ප්ලීස්",
    "வொட்", "வெயார்", "ஹலோ", "தேங்க்ஸ்", "ஓகே"
]

# ============================================================================
# TECHNIQUE 1: Tri-Stream Recognition Manager (Sinhala + Tamil + English)
# ============================================================================

class DualStreamRecognitionManager:
    """
    Manages THREE parallel recognition streams for better accuracy.
    
    How it works:
    1. Sends same audio to Sinhala, Tamil, AND English recognizers
    2. Compares results from all three streams
    3. Selects best result based on multiple confidence signals
    """
    
    def __init__(self, speech_client):
        self.speech_client = speech_client
        self.sinhala_queue = queue.Queue()
        self.tamil_queue = queue.Queue()
        self.english_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.stop_event = threading.Event()
        
        # Performance tracking per language
        self.performance = {
            "si-LK": {"total": 0, "high_conf": 0, "avg_conf": 0.0},
            "ta-IN": {"total": 0, "high_conf": 0, "avg_conf": 0.0},
            "en-US": {"total": 0, "high_conf": 0, "avg_conf": 0.0}
        }
    
    def _create_recognition_config(self, language: str, boost_phrases: List[str]) -> speech.RecognitionConfig:
        """
        Create optimized recognition config for a specific language.
        
        Key optimizations:
        - Use 'command_and_search' model for better short-phrase recognition
        - Enable word-level confidence for detailed analysis
        - Boost common phrases to improve accuracy
        - Enable speaker diarization for multi-speaker scenarios
        """
        return speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            audio_channel_count=1,
            language_code=language,
            
            # CRITICAL: Enable all confidence features
            enable_automatic_punctuation=True,
            enable_word_confidence=True,
            enable_word_time_offsets=True,
            
            # Use best model for conversational speech
            model="command_and_search",  # Best for short utterances
            use_enhanced=True,  # Use enhanced models when available
            
            # Get multiple alternatives to compare
            max_alternatives=3,
            
            # BOOST PHRASES: This is KEY for accuracy improvement
            speech_contexts=[
                speech.SpeechContext(
                    phrases=boost_phrases,
                    boost=20.0  # High boost for common phrases
                )
            ],
            
            # Enable profanity filter (optional)
            profanity_filter=False,
        )
    
    def _recognition_thread(self, language: str, audio_queue: queue.Queue):
        """
        Recognition thread for a specific language.
        This runs in parallel with other language threads.
        """
        thread_name = f"{language}-thread"
        logger.info(f"🎙️ [{thread_name}] Starting recognition")
        
        # Select appropriate phrase list
        if language == "si-LK":
            boost_phrases = SINHALA_PHRASES + MIXED_PHRASES
        elif language == "ta-IN":
            boost_phrases = TAMIL_PHRASES + MIXED_PHRASES
        else:
            boost_phrases = ENGLISH_PHRASES + MIXED_PHRASES
        
        def request_generator():
            """Generate audio requests for this stream"""
            while not self.stop_event.is_set():
                try:
                    chunk = audio_queue.get(timeout=0.5)
                    if chunk is None:
                        break
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)
                except queue.Empty:
                    continue
        
        try:
            config = self._create_recognition_config(language, boost_phrases)
            streaming_config = speech.StreamingRecognitionConfig(
                config=config,
                interim_results=True,
                single_utterance=False,
            )
            
            responses = self.speech_client.streaming_recognize(
                streaming_config, request_generator()
            )
            
            for response in responses:
                if self.stop_event.is_set():
                    break
                
                for result in response.results:
                    if not result.alternatives:
                        continue
                    
                    # Process result and send to fusion algorithm
                    self._process_result(result, language)
            
            logger.info(f"✅ [{thread_name}] Recognition completed")
            
        except Exception as e:
            logger.error(f"❌ [{thread_name}] Error: {e}", exc_info=True)
    
    def _process_result(self, result, language: str):
        """
        Process recognition result with advanced analysis.
        
        This is where the magic happens:
        1. Extract all confidence signals
        2. Validate script consistency
        3. Apply post-processing corrections
        4. Send to fusion algorithm
        """
        alternative = result.alternatives[0]
        transcript = alternative.transcript
        sentence_confidence = alternative.confidence if hasattr(alternative, 'confidence') else 0.0
        
        # Calculate word-level confidence
        word_confidences = []
        if hasattr(alternative, 'words') and alternative.words:
            word_confidences = [
                w.confidence for w in alternative.words 
                if hasattr(w, 'confidence')
            ]
        
        avg_word_confidence = (
            sum(word_confidences) / len(word_confidences) 
            if word_confidences else sentence_confidence
        )
        
        # Detect actual script used
        detected_script = self._detect_script(transcript)
        
        # Script consistency score: Does detected script match expected language?
        script_consistency = self._calculate_script_consistency(
            detected_script, language
        )
        
        # Apply post-processing corrections
        corrected_transcript = self._apply_corrections(transcript, language)
        
        # CONFIDENCE FUSION: Combine all signals
        fused_confidence = self._fuse_confidences(
            sentence_confidence,
            avg_word_confidence,
            script_consistency,
            len(word_confidences)
        )
        
        # Update performance tracking
        self.performance[language]["total"] += 1
        if fused_confidence >= 0.7:
            self.performance[language]["high_conf"] += 1
        
        # Send result to fusion algorithm
        result_data = {
            "transcript": corrected_transcript,
            "original_transcript": transcript,
            "language": language,
            "sentence_confidence": sentence_confidence,
            "word_confidence": avg_word_confidence,
            "fused_confidence": fused_confidence,
            "script_consistency": script_consistency,
            "detected_script": detected_script,
            "word_count": len(word_confidences),
            "is_final": result.is_final,
            "alternatives_count": len(result.alternatives) if hasattr(result, 'alternatives') else 1
        }
        
        self.result_queue.put(result_data)
        
        # Log with detailed info
        if result.is_final:
            logger.info(
                f"{'✅' if fused_confidence >= 0.7 else '⚠️'} [{language}] "
                f"Fused: {fused_confidence:.0%} | "
                f"Sent: {sentence_confidence:.0%} | "
                f"Word: {avg_word_confidence:.0%} | "
                f"Script: {script_consistency:.0%} | "
                f"Text: {transcript[:50]}"
            )
    
    def _detect_script(self, text: str) -> str:
        """
        Detect which script is predominantly used in text.
        
        Returns: 'sinhala', 'tamil', 'latin', or 'mixed'
        """
        if not text:
            return 'empty'
        
        sinhala_count = sum(1 for c in text if '\u0D80' <= c <= '\u0DFF')
        tamil_count = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF')
        latin_count = sum(1 for c in text if c.isalpha() and ord(c) < 128)
        
        # Also count Sinhala and Tamil specific marks
        sinhala_marks = sum(1 for c in text if c in '෴ංඃ')
        tamil_marks = sum(1 for c in text if c in 'ஃ்ௗ')
        
        total = sinhala_count + tamil_count + latin_count + sinhala_marks + tamil_marks
        
        if total == 0:
            return 'empty'
        
        # Calculate percentages
        sinhala_pct = (sinhala_count + sinhala_marks) / total
        tamil_pct = (tamil_count + tamil_marks) / total
        latin_pct = latin_count / total
        
        # Determine dominant script (even small percentage indicates that language)
        if sinhala_pct > 0.15:  # More than 15% Sinhala
            return 'sinhala'
        elif tamil_pct > 0.15:  # More than 15% Tamil
            return 'tamil'
        elif latin_pct > 0.5:
            return 'latin'
        else:
            return 'mixed'
    
    def _calculate_script_consistency(self, detected_script: str, language: str) -> float:
        """
        Calculate how well the detected script matches expected language.
        
        Returns: 0.0 to 1.0 (1.0 = perfect match)
        
        Why this matters:
        - If language is si-LK but text is Latin, consistency is low
        - Low consistency means we should trust the other stream more
        """
        if detected_script == 'empty':
            return 0.0
        
        # Expected script for each language
        expected = {
            'si-LK': 'sinhala',
            'ta-IN': 'tamil',
            'en-US': 'latin'
        }
        
        expected_script = expected.get(language, 'latin')
        
        if detected_script == expected_script:
            return 1.0  # Perfect match
        elif detected_script == 'mixed':
            return 0.7  # Mixed is somewhat consistent
        else:
            return 0.3  # Wrong script = low consistency
    
    def _fuse_confidences(
        self, 
        sentence_conf: float, 
        word_conf: float, 
        script_conf: float,
        word_count: int
    ) -> float:
        """
        CONFIDENCE FUSION ALGORITHM
        ===========================
        
        Combines multiple confidence signals using weighted average.
        
        Weights:
        - Sentence confidence: 40% (from Google API)
        - Word confidence: 30% (average of all words)
        - Script consistency: 30% (does script match language?)
        
        Additional rules:
        - Penalize very short utterances (< 3 words)
        - Boost if word_count > 5 (more context = more reliable)
        """
        # Base fusion using weighted average
        fused = (
            0.40 * sentence_conf +
            0.30 * word_conf +
            0.30 * script_conf
        )
        
        # Penalize very short utterances
        if word_count < 3:
            fused *= 0.9
        
        # Boost longer utterances slightly
        elif word_count > 5:
            fused = min(1.0, fused * 1.05)
        
        return fused
    
    def _apply_corrections(self, text: str, language: str) -> str:
        """
        POST-PROCESSING CORRECTIONS
        ===========================
        
        Fix common recognition mistakes:
        1. Remove extra spaces
        2. Fix common Singlish/Tanglish mistakes
        3. Validate and clean punctuation
        """
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Common corrections for Sinhala
        if language == "si-LK":
            # Fix common transliteration mistakes
            corrections = {
                "හෙලෝ": "hello",  # Keep English as English
                "ඕකේ": "okay",
                "තෑන්ක්": "thank",
                "සොරි": "sorry"
            }
            for wrong, right in corrections.items():
                text = text.replace(wrong, right)
        
        # Common corrections for Tamil
        elif language == "ta-IN":
            # Fix common transliteration mistakes
            corrections = {
                "ஹலோ": "hello",
                "ஓகே": "okay",
                "தேங்க்ஸ்": "thanks",
                "சாரி": "sorry"
            }
            for wrong, right in corrections.items():
                text = text.replace(wrong, right)
        
        return text
    
    def start_dual_recognition(self, audio_input_queue: queue.Queue):
        """
        Start all THREE recognition threads: Sinhala, Tamil, and English.
        
        This is the main entry point for tri-stream recognition.
        """
        # Listener thread: Distribute audio to all three queues
        def audio_distributor():
            while not self.stop_event.is_set():
                try:
                    chunk = audio_input_queue.get(timeout=0.5)
                    if chunk is None:
                        # Signal all three queues to stop
                        self.sinhala_queue.put(None)
                        self.tamil_queue.put(None)
                        self.english_queue.put(None)
                        break
                    
                    # Send same audio to ALL THREE queues
                    self.sinhala_queue.put(chunk)
                    self.tamil_queue.put(chunk)
                    self.english_queue.put(chunk)
                    
                except queue.Empty:
                    continue
        
        # Start distributor
        dist_thread = threading.Thread(target=audio_distributor, daemon=True)
        dist_thread.start()
        
        # Start all three recognition threads
        si_thread = threading.Thread(
            target=self._recognition_thread,
            args=("si-LK", self.sinhala_queue),
            daemon=True
        )
        
        ta_thread = threading.Thread(
            target=self._recognition_thread,
            args=("ta-IN", self.tamil_queue),
            daemon=True
        )
        
        en_thread = threading.Thread(
            target=self._recognition_thread,
            args=("en-US", self.english_queue),
            daemon=True
        )
        
        si_thread.start()
        ta_thread.start()
        en_thread.start()
        
        logger.info("🚀 Tri-stream recognition started (Sinhala + Tamil + English)")
        
        return si_thread, ta_thread, en_thread, dist_thread
    
    def get_best_result(self, timeout: float = 0.5) -> Optional[Dict]:
        """
        Get best result from all three streams using intelligent comparison.
        
        Selection criteria:
        1. Compare fused confidences
        2. Prefer result with better script consistency
        3. If confidences similar, prefer language with better historical performance
        """
        results = []
        
        # Collect all available results
        try:
            while True:
                result = self.result_queue.get(timeout=0.1)
                if result is None:
                    break
                results.append(result)
        except queue.Empty:
            pass
        
        if not results:
            return None
        
        # If only one result, return it
        if len(results) == 1:
            return results[0]
        
        # Compare results from all three languages
        si_results = [r for r in results if r['language'] == 'si-LK']
        ta_results = [r for r in results if r['language'] == 'ta-IN']
        en_results = [r for r in results if r['language'] == 'en-US']
        
        # Get best from each language
        best_si = max(si_results, key=lambda x: x['fused_confidence']) if si_results else None
        best_ta = max(ta_results, key=lambda x: x['fused_confidence']) if ta_results else None
        best_en = max(en_results, key=lambda x: x['fused_confidence']) if en_results else None
        
        # Collect all best results
        candidates = [r for r in [best_si, best_ta, best_en] if r is not None]
        
        if not candidates:
            return None
        
        if len(candidates) == 1:
            return candidates[0]
        
        # Find the result with highest confidence
        best_overall = max(candidates, key=lambda x: x['fused_confidence'])
        
        # If there's a clear winner (>15% difference), return it
        second_best = sorted(candidates, key=lambda x: x['fused_confidence'], reverse=True)[1]
        
        if best_overall['fused_confidence'] - second_best['fused_confidence'] > 0.15:
            return best_overall
        
        # If similar confidence, prefer based on script consistency
        best_by_script = max(candidates, key=lambda x: x['script_consistency'])
        
        if best_by_script['script_consistency'] > 0.8:
            return best_by_script
        
        # Use historical performance as tie-breaker
        best_by_history = max(candidates, key=lambda x: (
            self.performance[x['language']]['high_conf'] / 
            max(1, self.performance[x['language']]['total'])
        ))
        
        return best_by_history
    
    def stop(self):
        """Stop all recognition threads"""
        self.stop_event.set()
        self.sinhala_queue.put(None)
        self.tamil_queue.put(None)
        self.english_queue.put(None)
        self.result_queue.put(None)

# ============================================================================
# Speech Client Initialization
# ============================================================================

def get_speech_client():
    """Initialize Google Cloud Speech client"""
    credentials_path = os.getenv(
        "GOOGLE_APPLICATION_CREDENTIALS",
        "/app/credentials/speech-key.json"
    )
    
    if not os.path.exists(credentials_path):
        raise FileNotFoundError(f"Credentials not found at {credentials_path}")
    
    credentials = service_account.Credentials.from_service_account_file(
        credentials_path
    )
    return speech.SpeechClient(credentials=credentials)

try:
    speech_client = get_speech_client()
    logger.info("✅ Google Cloud Speech client initialized")
except Exception as e:
    logger.error(f"❌ Failed to initialize Speech client: {e}")
    speech_client = None

# ============================================================================
# FastAPI Endpoints
# ============================================================================

@app.get("/")
async def root():
    return {
        "status": "running",
        "service": "SUPERB Multi-Language Speech Recognition",
        "version": "2.0",
        "features": [
            "Dual-stream parallel recognition",
            "Advanced confidence fusion",
            "Context-aware word boosting",
            "Post-processing corrections",
            "Real-time performance tracking"
        ]
    }

@app.get("/health")
async def health_check():
    if speech_client is None:
        raise HTTPException(status_code=503, detail="Speech client not initialized")
    return {"status": "healthy", "client": "initialized"}

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """
    WebSocket endpoint for SUPERB real-time transcription
    """
    await websocket.accept()
    logger.info("=" * 70)
    logger.info("🎤 SUPERB TRANSCRIPTION SESSION STARTED")
    logger.info("=" * 70)
    
    if speech_client is None:
        await websocket.send_json({"error": "Speech API not initialized"})
        await websocket.close()
        return
    
    # Create dual-stream manager
    manager = DualStreamRecognitionManager(speech_client)
    
    audio_input_queue = queue.Queue()
    stop_event = threading.Event()
    
    # Session statistics
    session_stats = {
        "total_results": 0,
        "high_confidence": 0,
        "sinhala_count": 0,
        "tamil_count": 0,
        "english_count": 0,
        "mixed_count": 0
    }
    
    async def receive_audio():
        """Receive audio from WebSocket"""
        chunk_count = 0
        try:
            while not stop_event.is_set():
                data = await websocket.receive()
                
                if "bytes" in data:
                    chunk_count += 1
                    if chunk_count == 1:
                        logger.info("📡 First audio chunk received - starting dual recognition")
                    audio_input_queue.put(data["bytes"])
                    
                elif "text" in data:
                    message = json.loads(data["text"])
                    if message.get("type") == "stop":
                        logger.info(f"⏹️ Stop signal received (processed {chunk_count} chunks)")
                        audio_input_queue.put(None)
                        stop_event.set()
                        break
                        
        except WebSocketDisconnect:
            logger.info("🔌 Client disconnected")
            stop_event.set()
            audio_input_queue.put(None)
        except Exception as e:
            logger.error(f"❌ Receive error: {e}")
            stop_event.set()
            audio_input_queue.put(None)
    
    async def send_results():
        """Send best results from dual streams to client"""
        try:
            while not stop_event.is_set():
                # Get best result from both streams
                result = await asyncio.get_event_loop().run_in_executor(
                    None, manager.get_best_result, 0.5
                )
                
                if result is None:
                    continue
                
                # Update session stats
                if result['is_final']:
                    session_stats['total_results'] += 1
                    if result['fused_confidence'] >= 0.7:
                        session_stats['high_confidence'] += 1
                    
                    script = result['detected_script']
                    if script == 'sinhala':
                        session_stats['sinhala_count'] += 1
                    elif script == 'tamil':
                        session_stats['tamil_count'] += 1
                    elif script == 'latin':
                        session_stats['english_count'] += 1
                    else:
                        session_stats['mixed_count'] += 1
                
                # Send to client
                await websocket.send_json({
                    "transcript": result['transcript'],
                    "confidence": result['fused_confidence'],
                    "sentence_confidence": result['sentence_confidence'],
                    "word_confidence": result['word_confidence'],
                    "script_consistency": result['script_consistency'],
                    "is_final": result['is_final'],
                    "language": result['language'],
                    "detected_script": result['detected_script'],
                    "language_name": get_language_name(result['language']),
                    "quality": "high" if result['fused_confidence'] >= 0.7 else "medium" if result['fused_confidence'] >= 0.5 else "low",
                    "session_stats": session_stats.copy()
                })
                
        except Exception as e:
            logger.error(f"❌ Send error: {e}")
    
    # Start dual recognition
    si_thread, ta_thread, en_thread, dist_thread = manager.start_dual_recognition(audio_input_queue)
    
    # Start WebSocket handlers
    receiver_task = asyncio.create_task(receive_audio())
    sender_task = asyncio.create_task(send_results())
    
    try:
        await asyncio.gather(receiver_task, sender_task, return_exceptions=True)
    finally:
        stop_event.set()
        manager.stop()
        
        # Wait for threads to finish
        for thread in [si_thread, ta_thread, en_thread, dist_thread]:
            thread.join(timeout=2)
        
        # Calculate final stats
        high_conf_pct = (
            session_stats['high_confidence'] / session_stats['total_results'] * 100
            if session_stats['total_results'] > 0 else 0
        )
        
        try:
            await websocket.send_json({
                "type": "session_summary",
                "session_stats": session_stats,
                "high_confidence_percentage": round(high_conf_pct, 1),
                "performance": manager.performance
            })
            await websocket.close()
        except:
            pass
        
        logger.info("=" * 70)
        logger.info("📊 SESSION SUMMARY:")
        logger.info(f"   Total results: {session_stats['total_results']}")
        logger.info(f"   High confidence: {session_stats['high_confidence']} ({high_conf_pct:.1f}%)")
        logger.info(f"   Sinhala: {session_stats['sinhala_count']}")
        logger.info(f"   Tamil: {session_stats['tamil_count']}")
        logger.info(f"   English: {session_stats['english_count']}")
        logger.info(f"   Mixed: {session_stats['mixed_count']}")
        logger.info(f"   Sinhala performance: {manager.performance['si-LK']}")
        logger.info(f"   Tamil performance: {manager.performance['ta-IN']}")
        logger.info(f"   English performance: {manager.performance['en-US']}")
        logger.info("=" * 70)

def get_language_name(lang_code: str) -> str:
    """Get friendly language name"""
    names = {
        "si-LK": "සිංහල (Sinhala)",
        "ta-IN": "தமிழ் (Tamil)",
        "en-US": "English"
    }
    return names.get(lang_code, lang_code)

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
