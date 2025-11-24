import { DB } from "sqlite";

const DB_PATH = "gibber.sqlite";

// Singleton instance
let dbInstance: DB | null = null;

export function getDB() {
    if (dbInstance) return dbInstance;
    dbInstance = new DB(DB_PATH);
    return dbInstance;
}

export function initDB() {
    const db = getDB();

    db.execute(`
    CREATE TABLE IF NOT EXISTS gibber_dictionary (
      code TEXT PRIMARY KEY,
      embedding BLOB
    );
  `);

    console.log("SQLite database initialized.");
}

// Helper to convert array to blob for storage
export function floatArrayToBlob(array: number[]): Uint8Array {
    return new Uint8Array(new Float32Array(array).buffer);
}

// Helper to convert blob back to array
export function blobToFloatArray(blob: Uint8Array): Float32Array {
    return new Float32Array(blob.buffer, blob.byteOffset, blob.byteLength / 4);
}
