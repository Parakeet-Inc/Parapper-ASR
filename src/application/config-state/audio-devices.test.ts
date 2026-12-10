import { describe, expect, it } from "vitest";

import {
  buildAndroidMicrophoneOptions,
  buildOutputAudioDeviceOptions,
} from "./audio-devices";
import type { AudioDeviceInfo } from "../types";

describe("audio device options", () => {
  it("shows raw addresses only for same-name built-in microphones and keeps IDs in option values", () => {
    const androidInput = (
      id: number,
      displayName: string,
      kind: AudioDeviceInfo["input_kind"],
      address?: string,
    ): AudioDeviceInfo => ({
      id: `aaudio:${id}`,
      host: "AAudio",
      display_name: displayName,
      input_kind: kind,
      input_address: address,
      channels: 1,
      sample_rate: 48000,
    });
    const devices = [
      androidInput(12, "Tablet", "built_in", "bottom"),
      androidInput(25, "Phone", "built_in", "top"),
      androidInput(26, "Phone", "built_in", "vendor-slot-2"),
      androidInput(27, "Phone", "built_in"),
      androidInput(23, "USB Audio", "usb", "card=2;device=1"),
      androidInput(28, "USB Audio", "usb", "card=3;device=1"),
      androidInput(31, "Headphones", "bluetooth"),
    ];
    const labels = {
      built_in: "内蔵マイク",
      usb: "USB入力",
      bluetooth: "Bluetooth入力",
      headset: "ヘッドセット",
    };

    expect(
      buildAndroidMicrophoneOptions(
        devices,
        "システム既定",
        (kind) => labels[kind],
      ),
    ).toEqual([
      { value: "system-default-input", label: "システム既定" },
      {
        group: "AAudio",
        items: [
          { label: "内蔵マイク · Tablet", value: "AAudio\u0000aaudio:12" },
          {
            label: "内蔵マイク · Phone (top)",
            value: "AAudio\u0000aaudio:25",
          },
          {
            label: "内蔵マイク · Phone (vendor-slot-2)",
            value: "AAudio\u0000aaudio:26",
          },
          { label: "内蔵マイク · Phone", value: "AAudio\u0000aaudio:27" },
          {
            label: "USB入力 · USB Audio",
            value: "AAudio\u0000aaudio:23",
          },
          {
            label: "USB入力 · USB Audio",
            value: "AAudio\u0000aaudio:28",
          },
          {
            label: "Bluetooth入力 · Headphones",
            value: "AAudio\u0000aaudio:31",
          },
        ],
      },
    ]);
  });

  it("uses output kinds to distinguish same-name routes without exposing external addresses or selection IDs", () => {
    const output = (
      id: string,
      name: string,
      kind: AudioDeviceInfo["output_kind"],
      address?: string,
    ): AudioDeviceInfo => ({
      id,
      display_name: name,
      host: "AAudio",
      output_kind: kind,
      output_address: address,
      channels: 2,
      sample_rate: 48000,
    });
    const outputs = [
      output("aaudio:7", "Phone", "built_in_speaker", "speaker"),
      output("aaudio:8", "Phone", "built_in_speaker", "speaker-safe"),
      output("aaudio:12", "Phone", "earpiece", "receiver"),
      output("aaudio:19", "DAC", "usb", "card=2;device=1"),
      output("aaudio:22", "Headphones", "bluetooth", "00:11:22:33:44:55"),
      output("aaudio:24", "TV", "hdmi"),
      output("aaudio:28", "Other endpoint", undefined),
    ];
    const labels = {
      built_in_speaker: "内蔵スピーカー",
      earpiece: "受話口",
      usb: "USB出力",
      bluetooth: "Bluetooth出力",
      headset: "有線",
      hdmi: "HDMI出力",
      line: "ライン出力",
    };
    expect(
      buildOutputAudioDeviceOptions(outputs, (kind) => labels[kind]),
    ).toEqual([
      {
        group: "AAudio",
        items: [
          {
            label: "内蔵スピーカー · Phone (speaker)",
            value: "AAudio\u0000aaudio:7",
          },
          {
            label: "内蔵スピーカー · Phone (speaker-safe)",
            value: "AAudio\u0000aaudio:8",
          },
          { label: "受話口 · Phone", value: "AAudio\u0000aaudio:12" },
          { label: "USB出力 · DAC", value: "AAudio\u0000aaudio:19" },
          {
            label: "Bluetooth出力 · Headphones",
            value: "AAudio\u0000aaudio:22",
          },
          { label: "HDMI出力 · TV", value: "AAudio\u0000aaudio:24" },
          { label: "Other endpoint", value: "AAudio\u0000aaudio:28" },
        ],
      },
    ]);
  });
});
