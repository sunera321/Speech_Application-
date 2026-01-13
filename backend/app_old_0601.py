import os
import json
import asyncio
import numpy as np
from collections import deque
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import whisper
import logging
from typing import Dict, List
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Smart Multi-Language Speech-to-Text")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Whisper model - CHANGED TO TINY FOR LOW MEMORY
logger.info("🚀 Loading Whisper model...")
MODEL_SIZE = "tiny"  # Uses ~400MB RAM instead of 3GB
whisper_model = whisper.load_model(MODEL_SIZE)
logger.info(f"✅ Whisper '{MODEL_SIZE}' model loaded")

# Rest of the file continues...
