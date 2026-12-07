// 流语前端与本地语音引擎共享的数据结构与事件类型定义

export interface ProfileConfig {
  id: string;
  name: string;
  description: string;
  prompt: string;
}

export interface LiuyuConfig {
  recording_mode: "push_to_talk" | "toggle";
  push_to_talk_key: string;
  toggle_key: string;
  paste_last_key: string;
  paste_last_raw_key: string;
  audio_input_device: string;
  pre_roll_ms: number;
  audio_feedback: boolean;
  audio_feedback_volume: number;
  duck_system_volume: boolean;
  duck_volume_ratio: number;
  max_toggle_seconds: number;

  asr_engine: "qwen3_onnx" | "faster_whisper" | "parakeet_onnx";
  compute_device: "cuda" | "auto" | "cpu";
  whisper_model_size: "large-v3-turbo" | "medium" | "small" | "large-v3";
  qwen_model_dir: string;
  parakeet_model_dir: string;
  language_mode: "auto" | "zh" | "en";
  enable_local_number_norm: boolean;
  model_mirror_url: string;
  hotwords: string[];
  word_replacements: Record<string, string>;

  llm_enabled: boolean;
  llm_provider:
    | "openai_compatible"
    | "deepseek"
    | "gemini"
    | "anthropic"
    | "ollama"
    | "local_llama";
  llm_base_url: string;
  llm_api_key: string;
  llm_model: string;
  local_llm_endpoint: string;
  local_llm_model: string;
  offline_fallback_mode: "local_llm_then_raw" | "raw_only";
  llm_timeout_seconds: number;
  min_units_for_llm: number;
  chunk_units_limit: number;
  enable_output_guard: boolean;
  anti_domestication_strict: boolean;

  auto_switch_profile: boolean;
  default_profile_id: string;
  app_profile_map: Record<string, string>;
  site_profile_map: Record<string, string>;
  profiles: ProfileConfig[];

  input_method: "clipboard" | "typing";
  restore_clipboard: boolean;
  clipboard_restore_delay_ms: number;
  show_overlay: boolean;
}

export interface GpuInfo {
  has_nvidia_gpu: boolean;
  gpu_name: string;
  vram_mb: number;
  cuda_available: boolean;
  ctranslate2_cuda: boolean;
  sherpa_cuda: boolean;
  onnx_providers: string[];
}

export interface SttStatus {
  loaded: boolean;
  loading: boolean;
  configured_engine: string;
  active_engine: string;
  configured_device: string;
  active_provider: string;
  active_model_path: string;
  last_error: string;
  gpu: GpuInfo;
  models: {
    qwen3_onnx_ready: boolean;
    qwen3_onnx_dir: string;
    faster_whisper_local_ready: boolean;
    faster_whisper_dir: string;
  };
}

export interface LexiconSource {
  id: string;
  name: string;
  repo?: string;
  url: string;
  format?: string;
}

export interface LexiconStatus {
  cache_path: string;
  total_case_terms: number;
  curated_builtin_count: number;
  synced_sources: Record<
    string,
    {
      name: string;
      url: string;
      raw_count?: number;
      selected_count?: number;
      updated_at?: number;
    }
  >;
  default_sources: LexiconSource[];
}

export interface DictationContext {
  process_name: string;
  window_title: string;
  is_browser: boolean;
  matched_site: string;
  profile_id: string;
  profile_name: string;
  route_reason: string;
}

export interface DictationRecord {
  id: number;
  timestamp: number;
  duration_sec: number;
  stt_ms: number;
  llm_ms: number;
  asr_engine: string;
  asr_provider: string;
  profile_id: string;
  profile_name: string;
  app: string;
  mode: string;
  provider_label: string;
  fallback_reason: string;
  raw_text: string;
  final_text: string;
}

export type DictationPhase =
  | "idle"
  | "recording"
  | "transcribing"
  | "polishing"
  | "done"
  | "error";

export interface OverlayState {
  phase: DictationPhase;
  label: string;
  detail: string;
  previewText: string;
  mode: string;
  showOverlay: boolean;
  context: DictationContext | null;
}

export interface AudioDevice {
  index: number;
  name: string;
  hostapi: string;
  is_default: boolean;
  default_samplerate: number;
}

export interface EngineSnapshot {
  phase: DictationPhase;
  context: DictationContext | null;
  stt: SttStatus;
  lexicon: LexiconStatus;
  last_final_text: string;
  last_raw_text: string;
  recent: DictationRecord[];
}

export interface DownloadProgress {
  engine: string;
  file?: string;
  file_index?: number;
  total_files?: number;
  percent: number;
  status: string;
  error?: string;
}
