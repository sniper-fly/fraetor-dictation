# fraetor-dictation

録音開始/終了トリガーと無音区切りのバッチ認識 + SSE 疑似ストリーミング表示を提供する音声認識ライブラリ。
[Fraetor](https://github.com/sniper-fly/Fraetor) の `dictation` モジュールを抽出した独立パッケージ。

## ホストアプリとの責務境界

機能をライブラリとホストのどちらに置くかの判断基準は [`docs/boundary.md`](docs/boundary.md) を参照。

## アーキテクチャ

4層クリーンアーキテクチャ (Domain / Application / Infrastructure) を採用する。

- `dictation.domain`: 純粋な Pydantic モデルとポート (ABC)。サードパーティ SDK には依存しない。
- `dictation.application`: ユースケース/オーケストレーション。ポート型にのみ依存する。
- `dictation.infrastructure`: ポートの実装 (マイク入力、VAD、STTエンジン、SSE配信)。

依存方向は `infrastructure | application` → `domain` の一方向。

## インストール

```bash
uv add "fraetor-dictation @ git+https://github.com/sniper-fly/fraetor-dictation.git@v0.1.0"
```

`torch`/`torchaudio`はCPU版 (`+cpu`) を`[tool.uv.sources]`で指定している。`uv add`/`uv sync`経由のインストールでは正しくCPU版が解決されるが、`pip install`で直接インストールする場合はこの指定が無視されCUDA版が入るため、`uv`を使うことを前提とする。

## 公開ポート

ホスト側 (Fraetor / Tanakahn 等) は以下のポートを実装することで、STTエンジンやフックを差し替えられる。

| ポート | 役割 |
|---|---|
| `AudioCapturePort` | マイク音声キャプチャ |
| `SttEnginePort` | 音声認識エンジン |
| `SttEngineSpecPort` | エンジンの仕様 (名前・設定モデル・生成)。`STT_ENGINE_SPECS` に MAI / Gemini が登録済み |
| `SttLatencyHookPort` | STT 1リクエストごとの応答時間の通知先 (任意) |
| `SpeechActivityDetectorPort` | 発話区間検出 (VAD) |
| `EventBroadcasterPort` | SSE配信 |
| `SegmentLifecycleHookPort` | 発話区切りタイミングの外部フック (任意) |
| `RecognizedTextTransformPort` | recognizedイベントのテキスト変換フック (任意) |
| `SessionFinalizationHookPort` | セッション確定時の通知フック (必須) |

`create_audio_capture`/`create_stt_engine`/`create_vad` は標準実装 (sounddevice / Azure MAI Transcribe / Silero VAD) を組み立てるファクトリ関数。複数のSTTから選ぶ場合は `STT_ENGINE_SPECS[name]` の `settings_model` (設定の型・範囲・既定値) と `create()` を使う。

## STT 送信の失敗時の扱い

バッチ型エンジンは区間をカード(セッション)内で厳密に直列に送り、一時的なエラー(タイムアウト・通信エラー・HTTP 408/429/5xx・分類不能な例外)を
`SttRetryPolicy`(回数と1区間の上限時間)に従って自動で再送する。再送中は `segment_retrying`、打ち切ったときは `transcription_stalled` を SSE で配信する。

止まったセッションは確定フックを呼ばず `session_end {stalled: true}` を配信し、`TranscriptionJobRunner` が失敗区間の音声ごと保持する。
ホストは `TranscriptionJobRunner.retry(session_id)` で止まった区間から送り直せる(成功すると `session_end {stalled: false, retried_manually: true}`)。
保持するのは直近 `retained_sessions_fn()` 件のセッションだけで、外れたものは捨てて `retry_expired` を配信する。
カード同士は並列に処理するため、1枚が止まっていても後のカードは先に確定する。

## 最小利用例

`examples/minimal_usage.py` を参照。

## 開発

```bash
uv sync
uv run pytest
uv run mypy .
uv run ruff check
uv run ruff format --check
uv run lint-imports
```

### 実音声E2E (`tests/e2e/`)

録音済みWAVを実VAD・実MAIで認識する。HTTPサーバーは使わず、プロセス内で
`RecordingSessionService` を直接動かす。音声は本人の声を含むためGit管理外。
次の環境変数が未設定なら、通常の `uv run pytest` ではスキップされる。

- `FRAETOR_DICTATION_AUDIO_DIR`: WAV (16kHz/16bit/mono) のフォルダ。必要なファイルは `01`〜`04` と `06` の WAV (想定発話はFraetorの `tests/e2e/fixtures/audio/README.md` を参照)
- `FRAETOR_DICTATION_MAI_ENDPOINT` / `FRAETOR_DICTATION_MAI_API_KEY`: MAIの接続情報

資格情報をAWS SSMから取る場合は `scripts/run_e2e.sh` を使う (SSOログイン済みが前提)。
SSMパラメータ名は `DICTATION_SSM_MAI_ENDPOINT` / `DICTATION_SSM_MAI_API_KEY` で指定する。

## License

MIT

