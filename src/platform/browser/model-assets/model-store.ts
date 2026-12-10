import { modelCatalog } from "./model-catalog";
import type { RuntimeBundle } from "./runtime-download";
import type { modelContracts } from "../../../lib/model-contracts.generated";

export type ModelBundle = Record<
  keyof typeof modelContracts.kanaria.files,
  Blob
>;
export const runtimePrefix = "browser-runtime:";
const modelPrefixes = Object.values(modelCatalog).map(
  ({ cachePrefix }) => cachePrefix,
);

export async function openModelStore() {
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open("parapper-browser-models", 1);
    let abandoned = false;
    request.onupgradeneeded = () => request.result.createObjectStore("models");
    request.onsuccess = () => {
      if (abandoned) request.result.close();
      else resolve(request.result);
    };
    request.onerror = () => reject(request.error);
    request.onblocked = () => {
      // An open request can succeed after the other tab releases its connection.
      abandoned = true;
      reject(new Error("Close other Parapper tabs to access model storage"));
    };
  });
  return {
    load: <T extends ModelBundle | RuntimeBundle = ModelBundle>(key: string) =>
      new Promise<T | undefined>((resolve, reject) => {
        const transaction = db.transaction("models");
        const request = transaction.objectStore("models").get(key);
        request.onsuccess = () => resolve(request.result as T | undefined);
        request.onerror = () => reject(request.error);
      }),
    has: (key: string) =>
      new Promise<boolean>((resolve, reject) => {
        const request = db
          .transaction("models")
          .objectStore("models")
          .getKey(key);
        request.onsuccess = () => resolve(request.result !== undefined);
        request.onerror = () => reject(request.error);
      }),
    clear: () =>
      new Promise<void>((resolve, reject) => {
        const transaction = db.transaction("models", "readwrite");
        transaction.oncomplete = () => resolve();
        transaction.onabort = () =>
          reject(transaction.error ?? new Error("Model storage aborted"));
        transaction.objectStore("models").clear();
      }),
    save: (model: ModelBundle | RuntimeBundle, key: string) =>
      new Promise<void>((resolve, reject) => {
        const transaction = db.transaction("models", "readwrite");
        transaction.oncomplete = () => resolve();
        transaction.onabort = () =>
          reject(transaction.error ?? new Error("Model storage aborted"));
        const models = transaction.objectStore("models");
        models.put(model, key);
        const keys = models.getAllKeys();
        keys.onsuccess = () => {
          const kanaria = key.startsWith("kanaria-files:");
          const runtime = key.startsWith(runtimePrefix);
          const activePrefix = key.slice(0, key.indexOf(":") + 1);
          const runtimeRevision = key.split(":", 2).join(":") + ":";
          for (const previous of keys.result) {
            if (typeof previous !== "string" || previous === key) continue;
            if (previous.startsWith(runtimePrefix)) {
              if (runtime && !previous.startsWith(runtimeRevision))
                models.delete(previous);
              continue;
            }
            if (runtime) continue;
            // The original store used unprefixed keys exclusively for Kanaria.
            if (
              previous.startsWith(activePrefix) ||
              (kanaria &&
                !modelPrefixes.some((prefix) => previous.startsWith(prefix)))
            ) {
              models.delete(previous);
            }
          }
        };
      }),
  };
}
