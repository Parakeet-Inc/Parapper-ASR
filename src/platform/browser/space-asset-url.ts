/**
 * A private Static Space can authorize the document with a URL ticket even
 * when its authentication cookie is unavailable to subresources.
 */
export function spaceAssetUrl(asset: string | URL, base: string | URL): URL {
  const source = new URL(base);
  const url = new URL(asset, source);
  if (
    source.protocol === "https:" &&
    source.hostname.endsWith(".static.hf.space") &&
    url.origin === source.origin
  ) {
    const ticket = source.searchParams.get("__sign");
    if (ticket) url.searchParams.set("__sign", ticket);
  }
  return url;
}
