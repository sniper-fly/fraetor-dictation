"""fraetor-dictationの公開API。"""

from __future__ import annotations

from dictation.application.app_state import AppState
from dictation.application.recording_session_service import (
    RecordingSessionService,
)
from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    SttEvent,
    TranscriptionStalledEvent,
)
from dictation.domain.models import (
    Chunk,
    RecordingSession,
    SttCredentials,
    TranscriberConfig,
)
from dictation.domain.ports import (
    AudioCapturePort,
    EventBroadcasterPort,
    RecognizedTextTransformPort,
    SessionFinalizationHookPort,
    SpeechActivityDetectorPort,
    SttClientPort,
    SttEngineSpecPort,
    SttLatencyHookPort,
)
from dictation.domain.stt_settings import GeminiSettings, MaiSettings, SttRetryPolicy
from dictation.infrastructure.audio.factory import create_audio_capture
from dictation.infrastructure.audio.file_capture import FileAudioCapture
from dictation.infrastructure.messaging.sse_broadcaster import SSEBroadcaster
from dictation.infrastructure.stt.specs import STT_ENGINE_SPECS
from dictation.infrastructure.vad.factory import create_vad

__all__ = [
    "STT_ENGINE_SPECS",
    "AppState",
    "AudioCapturePort",
    "Chunk",
    "EventBroadcasterPort",
    "FileAudioCapture",
    "GeminiSettings",
    "MaiSettings",
    "RecognizedEvent",
    "RecognizedTextTransformPort",
    "RecordingSession",
    "RecordingSessionService",
    "SSEBroadcaster",
    "SegmentRetryingEvent",
    "SessionFinalizationHookPort",
    "SpeechActivityDetectorPort",
    "SttClientPort",
    "SttCredentials",
    "SttEngineSpecPort",
    "SttEvent",
    "SttLatencyHookPort",
    "SttRetryPolicy",
    "TranscriberConfig",
    "TranscriptionStalledEvent",
    "create_audio_capture",
    "create_vad",
]
