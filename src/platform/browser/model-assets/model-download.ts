import { modelCatalog } from "./model-catalog";
import type { BrowserModelId } from "./model-catalog";
import type { ModelBundle } from "./model-store";

const downloadOrder = ["tokens", "encoder", "decoder", "joiner"] as const;

export async function downloadBrowserModel(
  id: BrowserModelId,
  signal: AbortSignal,
  onReceivedBytes?: (bytes: number) => void,
) {
  const { url: base, files } = modelCatalog[id];
  const fetchFile = async (url: string) => {
    const response = await fetch(url, {
      signal,
      credentials: "omit",
      cache: "no-store",
    });
    if (!response.ok)
      throw new Error(
        `モデルのダウンロードに失敗しました (HTTP ${response.status})`,
      );
    const body =
      response.body && onReceivedBytes
        ? new Response(
            response.body.pipeThrough(
              new TransformStream<Uint8Array, Uint8Array>({
                transform(chunk, controller) {
                  onReceivedBytes(chunk.byteLength);
                  controller.enqueue(chunk);
                },
              }),
              { signal },
            ),
            { headers: response.headers },
          )
        : response;
    const blob = await body.blob().catch((cause: unknown) => {
      signal.throwIfAborted();
      throw new Error(
        "モデルを保存できません。端末の空き容量とネットワーク接続を確認してください",
        { cause },
      );
    });
    signal.throwIfAborted();
    if (!blob.size || blob.type.startsWith("text/html")) {
      throw new Error("モデルファイルの形式が正しくありません");
    }
    return blob;
  };
  const directory = new URL(
    base.endsWith("/") ? base : base + "/",
    globalThis.document?.baseURI,
  );
  const bundle = {} as ModelBundle;
  for (const role of downloadOrder) {
    bundle[role] = await fetchFile(new URL(files[role], directory).href);
  }
  if (bundle.tokens.size > 1024 * 1024)
    throw new Error("Invalid model token table");
  return bundle;
}
