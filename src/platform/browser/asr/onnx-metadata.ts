// ModelProto.metadata_props in the ONNX protobuf schema.
const metadataField = 14;
const maxEntryBytes = 4096;

function varint(bytes: Uint8Array, start: number): [number, number] {
  let value = 0;
  for (let index = start; index < Math.min(bytes.length, start + 8); index++) {
    const byte = bytes[index];
    value += (byte & 127) * 2 ** ((index - start) * 7);
    if (byte < 128 && Number.isSafeInteger(value)) return [value, index + 1];
  }
  throw new Error("Invalid ONNX field");
}

function field(bytes: Uint8Array, from = 0) {
  const [tag, afterTag] = varint(bytes, from);
  const number = Math.floor(tag / 8);
  const wire = tag % 8;
  if (!number) throw new Error("Invalid ONNX field number");
  if (wire === 2) {
    const [size, start] = varint(bytes, afterTag);
    return { number, wire, start, end: start + size };
  }
  if (wire === 0) {
    const [, end] = varint(bytes, afterTag);
    return { number, wire, start: afterTag, end };
  }
  if (wire === 1 || wire === 5)
    return {
      number,
      wire,
      start: afterTag,
      end: afterTag + (wire === 1 ? 8 : 4),
    };
  throw new Error("Unsupported ONNX field");
}

function stringEntry(bytes: Uint8Array, key: string) {
  let name: string | undefined;
  let value: string | undefined;
  const decode = new TextDecoder();
  for (let offset = 0; offset < bytes.length; ) {
    const { number, wire, start, end } = field(bytes, offset);
    if (end > bytes.length) throw new Error("Invalid ONNX metadata entry");
    if (wire === 2 && number === 1)
      name = decode.decode(bytes.subarray(start, end));
    if (wire === 2 && number === 2)
      value = decode.decode(bytes.subarray(start, end));
    offset = end;
  }
  return name === key ? value : undefined;
}

export async function readOnnxMetadata(model: Blob, key: string) {
  let offset = 0;
  // The graph is one length-delimited field. Skip its contents so probing
  // metadata works with large models in IndexedDB without copying the weights.
  for (let count = 0; count < 128 && offset < model.size; count++) {
    const header = new Uint8Array(
      await model.slice(offset, offset + 16).arrayBuffer(),
    );
    const { number, wire, start, end } = field(header);
    if (offset + end > model.size) throw new Error("Truncated ONNX field");
    if (
      number === metadataField &&
      wire === 2 &&
      end - start <= maxEntryBytes
    ) {
      const bytes = new Uint8Array(
        await model.slice(offset + start, offset + end).arrayBuffer(),
      );
      const value = stringEntry(bytes, key);
      if (value !== undefined) return value;
    }
    offset += end;
  }
  return undefined;
}
