"""
PRODUCTION Speech Recognition - Backend API
Optimized for Sri Lankan Parliament & Public Events
"""

import os, json, asyncio, threading, queue, re
from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import speech_v1 as speech
from google.oauth2 import service_account
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Production Speech API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# CONFIG
@dataclass
class Config:
    enable_sinhala: bool = True
    enable_tamil: bool = True
    enable_english: bool = True
    min_confidence: float = 0.45
    high_confidence: float = 0.70
    sentence_weight: float = 0.40
    word_weight: float = 0.30
    script_weight: float = 0.30
    confidence_diff: float = 0.15
    phrase_boost: float = 20.0
    min_words: int = 2

DEFAULT_CONFIG = Config()

# PHRASE BOOSTING
class PhraseManager:
    def __init__(self):
        self.sinhala = ["ආයුබෝවන්", "ස්තූතියි", "ගරු", "මන්ත්‍රී", "ප්‍රධාන", "අමාත්‍ය", "කථානායක", "විපක්ෂ", "නායක", "රජය", "පාර්ලිමේන්තුව", "කමිටුව", "යෝජනාව", "විවාදය", "ඡන්දය", "පනත", "කරන්න", "යන්න", "එන්න", "කියන්න", "බලන්න", "සාකච්ඡා", "තීරණය", "එක", "දෙක", "තුන", "ලක්ෂ", "කෝටි", "රුපියල්", "කොළඹ", "ශ්‍රී ලංකාව"]
        self.tamil = ["வணக்கம்", "நன்றி", "மாண்புமிகு", "உறுப்பினர்", "பிரதம", "அமைச்சர்", "சபாநாயகர்", "எதிர்க்கட்சி", "தலைவர்", "அரசாங்கம்", "பாராளுமன்றம்", "குழு", "முன்மொழிவு", "விவாதம்", "வாக்கெடுப்பு", "செய்ய", "போக", "வர", "சொல்ல", "பார்க்க", "விவாதிக்க", "முடிவு", "ஒன்று", "இரண்டு", "மூன்று", "இலட்சம்", "கோடி", "கொழும்பு", "இலங்கை"]
        self.english = ["honorable", "member", "parliament", "minister", "speaker", "opposition", "leader", "government", "committee", "motion", "debate", "vote", "bill", "budget", "policy", "propose", "second", "amend", "approve", "reject", "million", "billion", "rupees"]
        self.custom = {"si-LK": set(), "ta-IN": set(), "en-US": set()}
    
    def add_custom(self, lang: str, phrases: List[str]):
        self.custom[lang].update(phrases)
    
    def get(self, lang: str) -> List[str]:
        base = {"si-LK": self.sinhala, "ta-IN": self.tamil, "en-US": self.english}.get(lang, [])
        return base + list(self.custom.get(lang, []))

phrase_mgr = PhraseManager()

# TRI-STREAM MANAGER
class TriStreamManager:
    def __init__(self, client, config: Config):
        self.client = client
        self.cfg = config
        self.queues = {"si-LK": queue.Queue(), "ta-IN": queue.Queue(), "en-US": queue.Queue()}
        self.result_q = queue.Queue()
        self.stop = threading.Event()
        self.perf = {l: {"total": 0, "selected": 0, "conf_sum": 0.0} for l in ["si-LK", "ta-IN", "en-US"]}
    
    def _make_config(self, lang: str):
        return speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            audio_channel_count=1,
            language_code=lang,
            enable_automatic_punctuation=True,
            enable_word_confidence=True,
            enable_word_time_offsets=True,
            model="command_and_search",
            use_enhanced=True,
            max_alternatives=3,
            speech_contexts=[speech.SpeechContext(phrases=phrase_mgr.get(lang), boost=self.cfg.phrase_boost)],
            profanity_filter=False
        )
    
    def _thread(self, lang: str):
        logger.info(f"🎙️ [{lang}] Stream started")
        
        def gen():
            while not self.stop.is_set():
                try:
                    chunk = self.queues[lang].get(timeout=0.5)
                    if chunk is None: break
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)
                except queue.Empty: continue
        
        try:
            cfg = self._make_config(lang)
            stream_cfg = speech.StreamingRecognitionConfig(config=cfg, interim_results=True, single_utterance=False)
            responses = self.client.streaming_recognize(stream_cfg, gen())
            
            for resp in responses:
                if self.stop.is_set(): break
                for res in resp.results:
                    if not res.alternatives: continue
                    self._process(res, lang)
        except Exception as e:
            logger.error(f"❌ [{lang}] {e}")
    
    def _process(self, res, lang):
        alt = res.alternatives[0]
        text = alt.transcript.strip()
        if not text: return
        
        sent_conf = alt.confidence if hasattr(alt, 'confidence') else 0.0
        word_confs = [w.confidence for w in alt.words if hasattr(w, 'confidence')] if hasattr(alt, 'words') and alt.words else []
        word_conf = sum(word_confs) / len(word_confs) if word_confs else sent_conf
        word_cnt = len(word_confs)
        
        if res.is_final and word_cnt < self.cfg.min_words: return
        
        script = self._detect_script(text)
        script_conf = self._script_consistency(script, lang)
        fused = self._fuse(sent_conf, word_conf, script_conf, word_cnt)
        
        if res.is_final and fused < self.cfg.min_confidence: return
        
        self.perf[lang]["total"] += 1
        self.perf[lang]["conf_sum"] += fused
        
        self.result_q.put({
            "transcript": text,
            "language": lang,
            "sentence_confidence": round(sent_conf, 3),
            "word_confidence": round(word_conf, 3),
            "fused_confidence": round(fused, 3),
            "script_consistency": round(script_conf, 3),
            "detected_script": script,
            "word_count": word_cnt,
            "is_final": res.is_final,
            "timestamp": datetime.now().isoformat()
        })
        
        if res.is_final:
            q = "🟢" if fused >= self.cfg.high_confidence else "🟡" if fused >= 0.5 else "🔴"
            logger.info(f"{q} [{lang}] {fused:.0%} | {text[:50]}")
    
    def _detect_script(self, text):
        si = sum(1 for c in text if '\u0D80' <= c <= '\u0DFF')
        ta = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF')
        la = sum(1 for c in text if c.isalpha() and ord(c) < 128)
        tot = si + ta + la
        if tot == 0: return 'empty'
        if si/tot > 0.10: return 'sinhala'
        if ta/tot > 0.10: return 'tamil'
        if la/tot > 0.50: return 'latin'
        return 'mixed'
    
    def _script_consistency(self, script, lang):
        expected = {"si-LK": "sinhala", "ta-IN": "tamil", "en-US": "latin"}
        if script == 'empty': return 0.0
        if script == expected.get(lang): return 1.0
        if script == 'mixed': return 0.6
        return 0.2
    
    def _fuse(self, sent, word, script, cnt):
        base = self.cfg.sentence_weight * sent + self.cfg.word_weight * word + self.cfg.script_weight * script
        if cnt < 3: base *= 0.85
        elif cnt > 7: base = min(1.0, base * 1.05)
        return max(0.0, min(1.0, base))
    
    def start(self, audio_q):
        def dist():
            while not self.stop.is_set():
                try:
                    chunk = audio_q.get(timeout=0.5)
                    if chunk is None:
                        for q in self.queues.values(): q.put(None)
                        break
                    for lang, enabled in [("si-LK", self.cfg.enable_sinhala), ("ta-IN", self.cfg.enable_tamil), ("en-US", self.cfg.enable_english)]:
                        if enabled: self.queues[lang].put(chunk)
                except queue.Empty: continue
        
        threads = [threading.Thread(target=dist, daemon=True)]
        threads[0].start()
        
        for lang, enabled in [("si-LK", self.cfg.enable_sinhala), ("ta-IN", self.cfg.enable_tamil), ("en-US", self.cfg.enable_english)]:
            if enabled:
                t = threading.Thread(target=self._thread, args=(lang,), daemon=True)
                t.start()
                threads.append(t)
        
        return threads
    
    def get_best(self):
        results = []
        try:
            while True:
                r = self.result_q.get(timeout=0.1)
                if r is None: break
                results.append(r)
        except queue.Empty: pass
        
        if not results: return None
        
        finals = [r for r in results if r['is_final']]
        candidates = finals if finals else results
        
        if len(candidates) == 1:
            self.perf[candidates[0]['language']]['selected'] += 1
            return candidates[0]
        
        best = max(candidates, key=lambda x: x['fused_confidence'])
        if len(candidates) > 1:
            second = sorted(candidates, key=lambda x: x['fused_confidence'], reverse=True)[1]
            if best['fused_confidence'] - second['fused_confidence'] < self.cfg.confidence_diff:
                best = max(candidates, key=lambda x: x['script_consistency'])
        
        self.perf[best['language']]['selected'] += 1
        return best
    
    def shutdown(self):
        self.stop.set()
        for q in self.queues.values(): q.put(None)
        self.result_q.put(None)

# CLIENT INIT
def get_client():
    cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "/app/credentials/speech-key.json")
    if not os.path.exists(cred_path):
        raise FileNotFoundError(f"Credentials not found: {cred_path}")
    creds = service_account.Credentials.from_service_account_file(cred_path)
    return speech.SpeechClient(credentials=creds)

try:
    client = get_client()
    logger.info("✅ Speech client ready")
except Exception as e:
    logger.error(f"❌ Client init failed: {e}")
    client = None

# API ENDPOINTS
@app.get("/")
async def root():
    return {"status": "running", "service": "Production Tri-Stream Recognition", "version": "3.0"}

@app.get("/health")
async def health():
    return {"status": "healthy" if client else "unavailable"}

@app.get("/config")
async def get_cfg():
    return asdict(DEFAULT_CONFIG)

@app.post("/config")
async def update_cfg(update: Dict):
    for k, v in update.items():
        if hasattr(DEFAULT_CONFIG, k): setattr(DEFAULT_CONFIG, k, v)
    return {"status": "updated", "config": asdict(DEFAULT_CONFIG)}

@app.post("/phrases")
async def add_phrases(lang: str, phrases: List[str]):
    phrase_mgr.add_custom(lang, phrases)
    return {"status": "added", "language": lang, "count": len(phrases)}

@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    await ws.accept()
    logger.info("🎤 Session started")
    
    if not client:
        await ws.send_json({"error": "Client not initialized"})
        await ws.close()
        return
    
    mgr = TriStreamManager(client, DEFAULT_CONFIG)
    audio_q = queue.Queue()
    stop_evt = threading.Event()
    
    stats = {"total": 0, "high": 0, "si": 0, "ta": 0, "en": 0}
    
    async def recv():
        try:
            while not stop_evt.is_set():
                data = await ws.receive()
                if "bytes" in data:
                    audio_q.put(data["bytes"])
                elif "text" in data:
                    msg = json.loads(data["text"])
                    if msg.get("type") == "stop":
                        audio_q.put(None)
                        stop_evt.set()
                        break
        except WebSocketDisconnect:
            stop_evt.set()
            audio_q.put(None)
    
    async def send():
        try:
            while not stop_evt.is_set():
                res = await asyncio.get_event_loop().run_in_executor(None, mgr.get_best)
                if not res: continue
                
                if res['is_final']:
                    stats['total'] += 1
                    if res['fused_confidence'] >= DEFAULT_CONFIG.high_confidence:
                        stats['high'] += 1
                    scr = res['detected_script']
                    if scr == 'sinhala': stats['si'] += 1
                    elif scr == 'tamil': stats['ta'] += 1
                    elif scr == 'latin': stats['en'] += 1
                
                lang_names = {"si-LK": "සිංහල", "ta-IN": "தமிழ்", "en-US": "English"}
                quality = "high" if res['fused_confidence'] >= DEFAULT_CONFIG.high_confidence else "medium" if res['fused_confidence'] >= 0.5 else "low"
                
                await ws.send_json({
                    **res,
                    "language_name": lang_names.get(res['language'], res['language']),
                    "quality": quality,
                    "stats": stats.copy()
                })
        except: pass
    
    threads = mgr.start(audio_q)
    recv_task = asyncio.create_task(recv())
    send_task = asyncio.create_task(send())
    
    try:
        await asyncio.gather(recv_task, send_task, return_exceptions=True)
    finally:
        stop_evt.set()
        mgr.shutdown()
        for t in threads: t.join(timeout=2)
        
        try:
            await ws.send_json({"type": "summary", "stats": stats, "performance": mgr.perf})
            await ws.close()
        except: pass
        
        logger.info(f"📊 Session ended: {stats}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
