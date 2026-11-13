// Reads the backend's binary format (aaata_gtfs/vizapp/binpack.py): a uint32
// header length, a JSON header, padding to 8 bytes, then 8-byte-aligned arrays.

export type TypedArray = Float32Array | Float64Array | Uint8Array | Uint16Array | Int32Array;

export interface NdArray<T extends TypedArray = TypedArray> {
  data: T;
  shape: number[];
}

interface ArraySpec {
  dtype: "float32" | "float64" | "uint8" | "uint16" | "int32";
  shape: number[];
  offset: number;
}

const CTORS = {
  float32: Float32Array,
  float64: Float64Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
  int32: Int32Array,
} as const;

export interface Pack<M> {
  meta: M;
  arrays: Record<string, NdArray>;
}

export function unpack<M>(buf: ArrayBuffer): Pack<M> {
  const view = new DataView(buf);
  const h = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, h))) as {
    meta: M;
    arrays: Record<string, ArraySpec>;
  };
  const base = Math.ceil((4 + h) / 8) * 8;
  const arrays: Record<string, NdArray> = {};
  for (const [name, spec] of Object.entries(header.arrays)) {
    const count = spec.shape.reduce((a, b) => a * b, 1);
    const Ctor = CTORS[spec.dtype];
    arrays[name] = { data: new Ctor(buf, base + spec.offset, count), shape: spec.shape };
  }
  return { meta: header.meta, arrays };
}

/** A typed accessor that fails loudly if the backend didn't send an array. */
export function arr<T extends TypedArray>(pack: Pack<unknown>, name: string): NdArray<T> {
  const a = pack.arrays[name];
  if (!a) throw new Error(`response has no array ${name}`);
  return a as NdArray<T>;
}
