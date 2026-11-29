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
uv add "fraetor-dictation @ git+https://github.com/sniper-fly/fraetor-dictation.git@v0.6.0"
```

`torch`/`torchaudio`はCPU版 (`+cpu`) を`[tool.uv.sources]`で指定している。`uv add`/`uv sync`経由のインストールでは正しくCPU版が解決されるが、`pip install`で直接インストールする場合はこの指定が無視されCUDA版が入るため、`uv`を使うことを前提とする。

## 構成

1回の録音を「カード」として扱い、カードの中で「区切る → 区間キュー → 文字にする → 知らせる」を一方通行で流す。

- `RecordingSessionService`(窓口): 開始・終了・中止・再試行を受ける。開始でカードを作り、マイクをつなぐ
- カード: 区切り係(`SegmentCutter`、無音区切りで声のある区間だけを WAV にする)・区間キュー(`ChunkQueue`)・
  文字起こし係(`Transcriber`、先頭の区間から1件ずつ STT クライアントで送る)・結果の受け取り係を束ねる
- カード台帳(`CardRegistry`)と止まったカードの保持係(`StalledCardRetention`)は録音サービスの内側で組み立てる

ライブラリは文字を記録しない。`recognized` を区間の順に配信するだけで、区間ごとの記録・履歴はホストが持つ。

## 公開ポート

ホスト側 (Fraetor / Tanakahn 等) は以下のポートを実装することで、STTクライアントやフックを差し替えられる。

| ポート | 役割 |
|---|---|
| `AudioCapturePort` | マイク音声キャプチャ |
| `SttClientPort` | STT クライアント。WAV を1回送って文字を返す `transcribe(wav)`(別スレッドで呼ばれる)、例外の分類 `classify_error(exc)`、応答時間フックに渡す `engine_name` |
| `SttEngineSpecPort` | エンジンの仕様 (名前・設定モデル・`create(credentials, *, sample_rate, settings) -> SttClientPort`)。`STT_ENGINE_SPECS` に MAI / Gemini が登録済み |
| `SttLatencyHookPort` | STT 1リクエストごとの応答時間の通知先 (任意) |
| `SpeechActivityDetectorPort` | 発話区間検出 (VAD) |
| `EventBroadcasterPort` | SSE配信 |
| `RecognizedTextTransformPort` | recognizedイベントのテキスト変換フック (任意) |
| `SessionFinalizationHookPort` | セッション確定時の通知フック (必須)。`RecordingSession`(id・開始時刻・送信先)を渡す |

`create_audio_capture`/`create_vad` は標準実装 (sounddevice / Silero VAD) を組み立てるファクトリ関数。
STT クライアントは `STT_ENGINE_SPECS[name]` の `settings_model` (設定の型・範囲・既定値) と `create()` で作る。

## 録音サービスの使い方

`RecordingSessionService` の生成引数はすべてキーワード専用。

| 引数 | 内容 |
|---|---|
| `app_state` / `audio_capture` / `vad_factory` / `broadcaster` / `finalization_hook` | 状態・マイク・VAD の生成・SSE 配信・確定フック |
| `transcriber_config_fn: Callable[[], TranscriberConfig]` | STT クライアント・タイムアウト・リトライ設定の写しを返す。カード作成時と手動再試行時に1回ずつ呼ばれる |
| `retained_count_fn: Callable[[], int]` | 止まったカードの音声を何枚まで残すか |
| `segment_silence_sec_fn` / `max_session_duration_sec_fn` / `silence_timeout_sec_fn` | 無音区切り・録音の最大長・無音で自動終了するまでの秒数。録音開始時に読む |
| `text_transform` / `latency_hook` | 任意のフック |
| `sample_rate` | 任意 (既定 16000)。区間の WAV を作るのに使う |

公開メソッドは `start_session(...)`、`stop_session(...)`(終了)、`cancel_session(session_id) -> bool`、
`retry_session(session_id) -> bool`、`shutdown(timeout)`。終了・中止・再試行は受け付けたらすぐ返り、文字起こしはカードの中で進む。

**設定の原則**: 自動で行う処理(送信・自動リトライ)は録音開始時に写し取った `TranscriberConfig` を使い、
録音の途中で設定を変えても既存のカードには効かない。手動の再試行だけは押した時点の `transcriber_config_fn()` を使う
(例えば止まったカードを、設定で切り替えた別のエンジンで送り直せる)。

## STT 送信の失敗・中止・再試行

カードは区間を厳密に直列に送り、一時的なエラー(タイムアウト・通信エラー・HTTP 408/429/5xx・分類不能な例外)を
`SttRetryPolicy`(回数と1区間の上限時間)に従って自動で再送する。再送中は `segment_retrying`、打ち切ったときは `transcription_stalled` を SSE で配信する。

- **止まったカード**: 確定フックを呼ばず `session_end {stalled: true}` を配信し、送れていない区間の音声を保持する
- **中止** (`cancel_session`): 録音中・送信中のカードを止める。録音中ならマイクを外して停止の `status` を出す。
  応答待ちの通信は見捨てて(遅れて届いた結果は捨てる)、送れていない区間を残したまま止まったカードになる。
  `transcription_stalled {error_kind: "cancelled", message: "cancelled"}` を配信する
- **再試行** (`retry_session`): 止まったカードだけ受け付け、押した時点の設定で残りの区間を先頭から送る。
  成功すると `session_end {stalled: false, retried_manually: true}`
- **保持数**: 止まったカードは止まった順に直近 `retained_count_fn()` 枚だけ残し、外れたものは音声を捨てて `retry_expired` を配信する

カード同士は独立に処理するため、1枚が止まっていても後のカードは先に確定する。

## SSE イベント

| イベント | 中身 |
|---|---|
| `status` | 開始 `{recording: true, session_id, target_pane_id, target_pane_label, herdr_requested}`、停止 `{recording: false, session_id, herdr_send_confirmed}` |
| `recognized` | `{session_id, chunk_index, text}` |
| `processing` / `processing_done` | `{session_id, message}` / `{session_id}`(終了後と再試行の開始時) |
| `segment_retrying` | `{session_id, attempt, max_retries, wait_sec, error_kind, status_code}` |
| `transcription_stalled` | `{session_id, error_kind, status_code, message}` |
| `session_end` | `{session_id, stalled: true}` / `{session_id, stalled: false, retried_manually}` |
| `retry_expired` | `{session_id}` |
| `error` | 開始失敗 `{message}` |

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

録音済みWAVを実VAD・実MAIで認識する(中止・再試行の流れも含む)。HTTPサーバーは使わず、プロセス内で
`RecordingSessionService` を直接動かす。音声は本人の声を含むためGit管理外。
次の環境変数が未設定なら、通常の `uv run pytest` ではスキップされる。

- `FRAETOR_DICTATION_AUDIO_DIR`: WAV (16kHz/16bit/mono) のフォルダ。必要なファイルは `01`〜`04` と `06` の WAV (想定発話はFraetorの `tests/e2e/fixtures/audio/README.md` を参照)
- `FRAETOR_DICTATION_MAI_ENDPOINT` / `FRAETOR_DICTATION_MAI_API_KEY`: MAIの接続情報

資格情報をAWS SSMから取る場合は `scripts/run_e2e.sh` を使う (SSOログイン済みが前提)。
SSMパラメータ名は `DICTATION_SSM_MAI_ENDPOINT` / `DICTATION_SSM_MAI_API_KEY` で指定する。

## License

MIT

