import type { TFunction } from "i18next";
import {
  type Dispatch,
  type MutableRefObject,
  type SetStateAction,
  useEffect,
  useRef,
} from "react";

import {
  configuredLimit,
  trimRecognizedTextLog,
} from "../../components/ui/display";
import {
  normalizeParapperErrorPayload,
  notifyParapperIssue,
} from "../../components/ui/error";
import type { FrontendEvent, FrontendServices } from "../frontend-services";
import type {
  ConnectionStateEvent,
  InputLevelEvent,
  ParapperConfig,
  RecognizedTextEvent,
  TranslationTextEvent,
} from "../types";
import {
  DEFAULT_DEBUG_AUDIO_LOG_LIMIT,
  DEFAULT_RECOGNITION_LOG_LIMIT,
} from "./log-limits";
import {
  recognitionSourceRowId,
  sameRecognitionTurn,
} from "./recognition-source";
import { upsertRecognizedText } from "./recognized-text";
import {
  applyInputLevel,
  applyModelDownloadProgress,
  applyRecognitionStatus,
  applyVadState,
  type ModelState,
  type RuntimeState,
} from "./reducer";
import { upsertTranslatedText } from "./translated-text";
import { canNeoMainTextDelayTranslationSpeech } from "./use-connection-status";

const TRANSLATION_SPEECH_DELAY_WARNING_MS = 3000;

export const useFrontendEvents = ({
  events,
  configRef,
  setRuntime,
  setModel,
  setRecognizedTexts,
  setTranslatedTexts,
  applyConnectionState,
  t,
}: {
  events: FrontendServices["events"];
  configRef: MutableRefObject<ParapperConfig | null>;
  setRuntime: Dispatch<SetStateAction<RuntimeState>>;
  setModel: Dispatch<SetStateAction<ModelState>>;
  setRecognizedTexts: Dispatch<SetStateAction<RecognizedTextEvent[]>>;
  setTranslatedTexts: Dispatch<SetStateAction<TranslationTextEvent[]>>;
  applyConnectionState: (
    target: ConnectionStateEvent["target"],
    found: boolean,
    detail?: string | null,
  ) => void;
  t: TFunction;
}) => {
  const cancelledTurnsRef = useRef(new Set<string>());

  useEffect(() => {
    const applyEvent = (event: FrontendEvent) => {
      switch (event.type) {
        case "recognitionStatusChanged":
          setRuntime((current) =>
            applyRecognitionStatus(current, event.payload),
          );
          break;
        case "inputLevelChanged": {
          const level = parseInputLevelEvent(event.payload);
          setRuntime((current) =>
            applyInputLevel(
              current,
              level.preGain,
              level.postGain,
              level.sourceId,
            ),
          );
          break;
        }
        case "vadStateChanged":
          setRuntime((current) => applyVadState(current, event.payload));
          break;
        case "recognizedTextReceived": {
          const key = recognitionSourceRowId(event.payload.source);
          if (cancelledTurnsRef.current.has(key)) break;
          if (event.payload.is_final && !event.payload.text.trim()) {
            cancelledTurnsRef.current.add(key);
            setTranslatedTexts((texts) =>
              texts.filter(
                (text) =>
                  !sameRecognitionTurn(text.source, event.payload.source),
              ),
            );
          }
          const eventConfig = configRef.current;
          setRecognizedTexts((texts) =>
            trimRecognizedTextLog(
              upsertRecognizedText(texts, event.payload),
              configuredLimit(
                eventConfig?.recognition_log_limit,
                DEFAULT_RECOGNITION_LOG_LIMIT,
              ),
              configuredLimit(
                eventConfig?.debug_audio_log_limit,
                DEFAULT_DEBUG_AUDIO_LOG_LIMIT,
              ),
            ),
          );
          break;
        }
        case "translationTextReceived":
          if (
            cancelledTurnsRef.current.has(
              recognitionSourceRowId(event.payload.source),
            )
          )
            break;
          setTranslatedTexts((texts) =>
            upsertTranslatedText(texts, event.payload),
          );
          break;
        case "speechRequestReceived": {
          const eventConfig = configRef.current;
          if (
            event.payload.source_kind === "translation" &&
            event.payload.status === "accepted" &&
            event.payload.elapsed_millis >=
              TRANSLATION_SPEECH_DELAY_WARNING_MS &&
            eventConfig &&
            canNeoMainTextDelayTranslationSpeech(eventConfig)
          ) {
            setRuntime((current) => ({
              ...current,
              translationSpeechDelaySuspected: true,
            }));
          }
          break;
        }
        case "asrMissing":
          setRuntime((current) => ({
            ...current,
            asrWarning: event.payload.reason,
          }));
          break;
        case "oscMuteStateChanged":
          setRuntime((current) => ({
            ...current,
            oscMuted: event.payload.muted,
          }));
          break;
        case "connectionStateChanged": {
          const { target, found, detail } = event.payload;
          applyConnectionState(target, found, detail);
          break;
        }
        case "modelDownloadProgressed":
          setModel((current) =>
            applyModelDownloadProgress(current, event.payload),
          );
          break;
        case "applicationError": {
          const payload = normalizeParapperErrorPayload(event.payload);
          setRuntime((current) => ({ ...current, lastError: payload }));
          notifyParapperIssue(payload);
          break;
        }
      }
    };

    const unsubscribe = events.subscribe(applyEvent);

    return () => {
      void unsubscribe.then((stop) => stop());
    };
  }, [configRef, events, t]);
};

const parseInputLevelEvent = (
  payload: InputLevelEvent | number,
): { preGain: number; postGain: number; sourceId: string | null } => {
  if (typeof payload === "number") {
    return {
      preGain: payload,
      postGain: payload,
      sourceId: null,
    };
  }
  return {
    preGain: payload.pre_gain_level,
    postGain: payload.post_gain_level,
    sourceId: payload.source_id ?? null,
  };
};
