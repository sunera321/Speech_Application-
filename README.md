# 🏛️ Parliament Speech Recognition System

Real-time tri-language speech recognition optimized for Sri Lankan Parliament and public events. Supports simultaneous Sinhala (සිංහල), Tamil (தமிழ்), and English transcription with intelligent confidence fusion.

---

## 🎯 Features

- **Tri-Stream Recognition**: Parallel processing of 3 languages simultaneously
- **Intelligent Selection**: Automatic best-result selection based on fused confidence scores
- **Real-time Transcription**: Live WebSocket streaming with <300ms latency
- **Confidence Fusion**: Multi-factor scoring (sentence confidence + word confidence + script detection)
- **Phrase Boosting**: Domain-specific vocabulary for parliament and official events
- **Web Interface**: Responsive UI with live metrics and quality indicators
- **Production Ready**: Docker containerization with TLS/SSL support

---

## 🏗️ Architecture

```
┌─────────────┐
│   Browser   │  Microphone → 16kHz PCM Audio
└──────┬──────┘
       │ WebSocket (wss://)
       ↓
┌─────────────────────────────────────┐
│         Nginx (Frontend)            │
│  - Serves UI (index.html)           │
│  - TLS/SSL termination              │
│  - Reverse proxy to backend         │
└──────────────┬──────────────────────┘
               │ /api/ws/transcribe
               ↓
┌─────────────────────────────────────┐
│    FastAPI Backend (Python)         │
│  ┌─────────────────────────────┐   │
│  │  TriStreamManager           │   │
│  │  ┌────────┬────────┬───────┐│   │
│  │  │Sinhala │ Tamil  │English││   │
│  │  │Thread  │Thread  │Thread ││   │
│  │  └───┬────┴───┬────┴───┬───┘│   │
│  └──────┼────────┼────────┼────┘   │
│         ↓        ↓        ↓         │
│    ┌────────────────────────────┐  │
│    │  Google Cloud Speech API   │  │
│    └────────────────────────────┘  │
│         ↓        ↓        ↓         │
│    ┌──────────────────────┐        │
│    │  Confidence Fusion   │        │
│    │  (Pick Best Result)  │        │
│    └──────────┬───────────┘        │
└───────────────┼────────────────────┘
                ↓
         JSON Transcript
```

---

## 📋 Prerequisites

- **Docker** & **Docker Compose**
- **Google Cloud Project** with Speech-to-Text API enabled
- **Service Account JSON** key file
- (Optional) **Domain name** for public deployment with TLS

---

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone <repository-url>
cd Speech_Application-
```

### 2. Setup Google Cloud Credentials

1. Create a Google Cloud project
2. Enable **Speech-to-Text API**
3. Create a **Service Account** with Speech API permissions
4. Download the JSON key file
5. Place it in `credentials/speech-key.json`

```bash
mkdir -p credentials
# Copy your key file to credentials/speech-key.json
```

### 3. Build and Run

```bash
docker compose up -d --build
```

### 4. Access Application

- **Local**: http://localhost
- **With SSL**: https://your-domain.com (after SSL setup)

---

## 🔧 Configuration

### Backend Configuration

Edit configuration via API or modify defaults in `backend/app.py`:

```python
class Config:
    enable_sinhala: bool = True       # Enable Sinhala recognition
    enable_tamil: bool = True         # Enable Tamil recognition
    enable_english: bool = True       # Enable English recognition
    min_confidence: float = 0.45      # Minimum confidence to accept
    high_confidence: float = 0.70     # Threshold for "high quality"
    sentence_weight: float = 0.40     # Weight for sentence confidence
    word_weight: float = 0.30         # Weight for word confidence
    script_weight: float = 0.30       # Weight for script consistency
    confidence_diff: float = 0.15     # Threshold for tiebreaking
    phrase_boost: float = 20.0        # Phrase boosting strength
    min_words: int = 2                # Minimum words for final result
```

### Runtime Configuration (via API)

**Get current config:**
```bash
curl http://localhost:8000/config
```

**Update config:**
```bash
curl -X POST http://localhost:8000/config \
  -H "Content-Type: application/json" \
  -d '{"min_confidence": 0.5, "phrase_boost": 25.0}'
```

**Add custom phrases:**
```bash
curl -X POST "http://localhost:8000/phrases?lang=si-LK" \
  -H "Content-Type: application/json" \
  -d '["අධිකරණය", "ව්‍යවස්ථාව"]'
```

---

## 📁 Project Structure

```
Speech_Application-/
├── backend/
│   ├── app.py              # Main FastAPI application
│   ├── requirements.txt    # Python dependencies
│   └── app_old_*.py        # Previous versions
├── frontend/
│   ├── index.html          # Web UI (active)
│   └── index.html.*        # Previous versions
├── nginx/
│   ├── ssl.conf            # Nginx reverse proxy config
│   └── ssl.conf.backup     # Backup config
├── credentials/
│   └── speech-key.json     # Google service account (DO NOT COMMIT!)
├── docker-compose.yml      # Container orchestration
├── Dockerfile              # Backend container image
├── check.sh                # SSL certificate setup script
└── README.md               # This file
```

---

## 🔐 SSL/TLS Setup (Production)

### Prerequisites
- Domain name (e.g., `myspeechapp.duckdns.org`)
- Port 80 and 443 open on your server

### Setup Steps

1. **Edit `check.sh`:**
   ```bash
   DOMAIN="your-domain.com"
   EMAIL="your-email@example.com"
   ```

2. **Update path in script:**
   ```bash
   cd /path/to/speech-app  # Change to your actual path
   ```

3. **Run SSL setup:**
   ```bash
   chmod +x check.sh
   sudo ./check.sh
   ```

4. **Verify certificates:**
   ```bash
   sudo ls -la /etc/letsencrypt/live/your-domain.com/
   ```

### Auto-Renewal

Certificates auto-renew. To manually renew:
```bash
docker compose run --rm certbot renew
docker compose restart frontend
```

---

## 🎤 How It Works

### Step-by-Step Execution

1. **Startup**: Docker builds backend (Python + FastAPI) and frontend (Nginx)
2. **Initialization**: Backend loads Google credentials, creates Speech client
3. **User Opens Browser**: Nginx serves `index.html`
4. **User Clicks Start**:
   - Browser requests microphone access
   - JavaScript captures audio, resamples to 16kHz, converts to PCM
   - WebSocket connects to `/api/ws/transcribe`
5. **Audio Processing Loop**:
   - Browser sends PCM chunks every ~256ms
   - Backend distributes to 3 parallel queues (Sinhala, Tamil, English)
   - Each thread streams to Google Speech API
   - Results collected in shared queue
6. **Result Selection**:
   - Backend compares all 3 language results
   - Calculates fused confidence (sentence + word + script)
   - Sends best result to browser
7. **Display**: Browser shows transcript with color-coded confidence

### Confidence Fusion Formula

```python
fused_confidence = (0.40 × sentence_conf) + 
                   (0.30 × word_conf) + 
                   (0.30 × script_consistency)

# Adjustments:
# - If <3 words: multiply by 0.85
# - If >7 words: multiply by 1.05
# - Clamped to [0.0, 1.0]
```

### Script Detection

- **Sinhala**: Unicode range `\u0D80–\u0DFF` (>10% of text)
- **Tamil**: Unicode range `\u0B80–\u0BFF` (>10% of text)
- **Latin/English**: ASCII letters (>50% of text)
- **Mixed**: Combination of scripts

---

## 🔌 API Endpoints

### REST Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Service status |
| GET | `/health` | Health check |
| GET | `/config` | Get current configuration |
| POST | `/config` | Update configuration |
| POST | `/phrases` | Add custom phrases for boosting |

### WebSocket Endpoint

**Endpoint**: `/ws/transcribe`

**Client → Server**:
- Binary: PCM audio chunks (16kHz, 16-bit, mono)
- JSON: `{"type": "stop"}` to end session

**Server → Client**:
```json
{
  "transcript": "ආයුබෝවන්",
  "language": "si-LK",
  "language_name": "සිංහල",
  "sentence_confidence": 0.92,
  "word_confidence": 0.89,
  "fused_confidence": 0.91,
  "script_consistency": 1.0,
  "detected_script": "sinhala",
  "word_count": 1,
  "is_final": true,
  "quality": "high",
  "timestamp": "2026-01-17T10:30:45.123456"
}
```

---

## 🛠️ Troubleshooting

### Container Fails to Start

**Check logs:**
```bash
docker compose logs backend
docker compose logs frontend
```

**Common issues:**
- Missing credentials file → Check `credentials/speech-key.json` exists
- Port already in use → Stop other services on ports 80, 443, 8000
- Docker daemon not running → Start Docker Desktop

### Healthcheck Failing

**Fix**: Add `requests` library (if missing) or use `curl`-based healthcheck

**Option A** - Add to `backend/requirements.txt`:
```
requests==2.31.0
```

**Option B** - Modify `Dockerfile` healthcheck:
```dockerfile
HEALTHCHECK CMD curl -fsS http://localhost:8000/health || exit 1
```

### WebSocket Connection Errors

- **Browser console**: Check for WebSocket errors
- **Backend logs**: Look for authentication failures
- **Nginx**: Verify proxy configuration in `nginx/ssl.conf`

### Low Confidence Results

**Adjust thresholds:**
```bash
curl -X POST http://localhost:8000/config \
  -H "Content-Type: application/json" \
  -d '{"min_confidence": 0.35}'
```

**Add domain phrases:**
```bash
curl -X POST "http://localhost:8000/phrases?lang=si-LK" \
  -H "Content-Type: application/json" \
  -d '["custom_word1", "custom_word2"]'
```

### Google API Quota Exceeded

- Check Google Cloud Console → Speech-to-Text quotas
- Upgrade to paid tier if needed
- Limit concurrent sessions

---

## 📊 Performance

- **Latency**: <300ms end-to-end
- **Memory**: ~512MB per backend container
- **Concurrent Sessions**: 5-10 per 1GB RAM
- **Audio Processing**: Real-time (16kHz, 16-bit PCM)

---

## 🔒 Security Notes

⚠️ **Important**:
- **Never commit** `credentials/speech-key.json` to Git
- Add to `.gitignore`: `credentials/`
- Rotate keys if accidentally exposed
- Use read-only mounts in production
- Enable CORS restrictions in production
- Add authentication for public deployments

---

## 📝 License

[Add your license here]

---

## 👥 Contributors

[Add contributors here]

---

## 📞 Support

For issues and questions:
- **Email**: konara2021@gmail.com
- **Issues**: [GitHub Issues](your-repo-url/issues)

---

## 🗺️ Roadmap

- [ ] Add authentication/authorization
- [ ] Support more languages
- [ ] Export transcripts (TXT, SRT, VTT)
- [ ] Speaker diarization
- [ ] Offline mode with local models
- [ ] Mobile app support
- [ ] Real-time translation

---

**Built with ❤️ for Sri Lankan Parliament & Public Events**
