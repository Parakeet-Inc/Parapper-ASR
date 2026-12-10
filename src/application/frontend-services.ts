import type {
  AsrMissingEvent,
  AsrModel,
  AudioDeviceInfo,
  ConfigPreset,
  ConnectionStateEvent,
  InputLevelEvent,
  LocalTranslationModel,
  ModelDownloadProgress,
  ModelStatus,
  OscMuteStateEvent,
  ParapperConfig,
  ParapperErrorPayload,
  RecognizedTextEvent,
  RecognitionStatus,
  SpeechRequestEvent,
  TranslationHttpListenerStatus,
  TranslationTextEvent,
  VadStateEvent,
} from "./types";

export type Unsubscribe = () => void;

export type FrontendEvent =
  | { type: "recognitionStatusChanged"; payload: RecognitionStatus }
  | { type: "inputLevelChanged"; payload: InputLevelEvent | number }
  | { type: "vadStateChanged"; payload: VadStateEvent }
  | { type: "recognizedTextReceived"; payload: RecognizedTextEvent }
  | { type: "translationTextReceived"; payload: TranslationTextEvent }
  | { type: "speechRequestReceived"; payload: SpeechRequestEvent }
  | { type: "asrMissing"; payload: AsrMissingEvent }
  | { type: "oscMuteStateChanged"; payload: OscMuteStateEvent }
  | { type: "connectionStateChanged"; payload: ConnectionStateEvent }
  | { type: "modelDownloadProgressed"; payload: ModelDownloadProgress }
  | { type: "applicationError"; payload: ParapperErrorPayload };

export interface ConfigService {
  load(): Promise<ParapperConfig>;
  save(config: ParapperConfig): Promise<ParapperConfig>;
  reset(): Promise<ParapperConfig>;
}

export interface RecognitionControlService {
  status(): Promise<RecognitionStatus>;
  start(beforeStart?: () => Promise<void>): Promise<RecognitionStatus>;
  stop(): Promise<RecognitionStatus>;
  openMicrophonePermissionSettings?(): Promise<void>;
}

export interface FrontendEventService {
  subscribe(listener: (event: FrontendEvent) => void): Promise<Unsubscribe>;
}

export type BrowserModeId = "ja-simple" | "ja-streaming";

export type BrowserModeOption = {
  id: BrowserModeId;
  selected: boolean;
  models: AsrModel[];
  totalBytes: number;
  downloadBytes: number;
};

export type BrowserModelDownloadProgress = {
  phase: "downloading" | "preparing";
  receivedBytes: number;
  totalBytes: number;
};

export interface BrowserModelService {
  list(): Promise<BrowserModeOption[]>;
  deleteStoredModels(): Promise<ModelStatus>;
  select(
    mode: BrowserModeId,
    signal: AbortSignal,
    onProgress: (progress: BrowserModelDownloadProgress) => void,
  ): Promise<ModelStatus>;
}

export interface ModelService {
  browser?: BrowserModelService;

  status(): Promise<ModelStatus>;
  hasAnyInstalled(): Promise<boolean>;
  download(config: ParapperConfig): Promise<ModelStatus>;
  downloadLocalTranslation(model: LocalTranslationModel): Promise<boolean>;
  isLocalTranslationInstalled(model: LocalTranslationModel): Promise<boolean>;
}

export interface AudioDeviceService {
  inputDevices(): Promise<AudioDeviceInfo[]>;
  outputDevices(): Promise<AudioDeviceInfo[]>;
  requestLoopbackPermission(): Promise<boolean>;
  openLoopbackPermissionSettings(): Promise<void>;
}

export interface PresetService {
  list(): Promise<ConfigPreset[]>;
  save(name: string, config: ParapperConfig): Promise<ConfigPreset[]>;
  delete(name: string): Promise<ConfigPreset[]>;
}

export interface ConnectionService {
  checkNeo(enabled: boolean, port: number): Promise<boolean>;
  checkVrchat(enabled: boolean): Promise<boolean>;
  findNeoPort(): Promise<number | null>;
  findYncPluginPort(): Promise<number | null>;
  fetchNeoVoices(port: number): Promise<string[]>;
}

export interface SpeechControlService {
  stop(port: number): Promise<void>;
}

export interface HotwordReadingService {
  suggest(surface: string): Promise<string[]>;
}

export interface TranslationServerService {
  status(): Promise<TranslationHttpListenerStatus>;
  start(
    port: number,
    model: LocalTranslationModel,
  ): Promise<TranslationHttpListenerStatus>;
  stop(): Promise<TranslationHttpListenerStatus>;
}

export type SaveTextFileRequest = {
  defaultFileName: string;
  content: string;
};

export type SaveBinaryFileRequest = {
  defaultFileName: string;
  content: number[];
};

export type RustLicensesDocument = {
  licenses: {
    name: string;
    text: string;
    used_by: { crate: { name: string; version: string } }[];
  }[];
};

export interface SystemIntegrationService {
  saveRecognitionCsv(request: SaveTextFileRequest): Promise<string | null>;
  saveAsrInputWav(request: SaveBinaryFileRequest): Promise<string | null>;
  openExternalUrl(url: string): Promise<void>;
  playAudio(samples: number[], sampleRate: number): Promise<void>;
  loadRustLicenses(): Promise<RustLicensesDocument>;
}

export type LanCaptionReceiverState = {
  profile_id: string;
  running: boolean;
  connected: boolean;
};

export type FrontendServices = {
  lanCaptionReceiver?: {
    start(
      profileId: string,
      bindIp: string,
      browserUrl: string | null,
    ): Promise<{
      qr_path: string;
      qr_size: number;
      address: string;
      valid_for_ms: number;
    }>;
    stop(profileId: string): Promise<void>;
    status(profileId: string): Promise<LanCaptionReceiverState>;
    subscribe(
      listener: (state: LanCaptionReceiverState) => void,
    ): Promise<Unsubscribe>;
  };
  lanCaptionSender?: {
    scanAndConnect(
      name: string,
      color: import("./types").SttProfileDisplayColor,
      scannerPrompt: string,
    ): Promise<void>;
    connected(): Promise<boolean>;
    updateProfile(profile: import("./types").LanChildProfile): Promise<boolean>;
    disconnect(): Promise<void>;
    subscribe(listener: (connected: boolean) => void): Promise<Unsubscribe>;
  };
  config: ConfigService;
  recognition: RecognitionControlService;
  events: FrontendEventService;
  models: ModelService;
  audioDevices: AudioDeviceService;
  presets: PresetService;
  connections: ConnectionService;
  speech: SpeechControlService;
  hotwordReadings: HotwordReadingService;
  translationServer: TranslationServerService;
  system: SystemIntegrationService;
};

export type FrontendCapabilities = {
  browser?: boolean;
  mobile?: boolean;
  localAudioDevices: boolean;
  outputAudioDevices: boolean;
  modelManagement: boolean;
  systemAudioPermission: boolean;
  externalConnectionProbe: boolean;
  fileExport: boolean;
  recognitionControl: boolean;
  speechControl: boolean;
  localTranslationServer: boolean;
};
