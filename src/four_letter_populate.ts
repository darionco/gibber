import { db, initDB, floatArrayToBlob } from "./db.ts";
import { getEmbeddings } from "./vertex.ts";
import { getDB } from "./four_letter_db.ts";

const BATCH_SIZE = 250; // Reduced batch size for stability
const LIMIT: number = -1; // Full run

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function* generatePermutations() {
    const alphabet = "abcdefghijklmnopqrstuvwxyz";
    for (let i = 0; i < alphabet.length; i++) {
        for (let j = 0; j < alphabet.length; j++) {
            for (let k = 0; k < alphabet.length; k++) {
                for (let l = 0; l < alphabet.length; l++) {
                    yield `${alphabet[i]}${alphabet[j]}${alphabet[k]}${alphabet[l]}`;
                }
            }
        }
    }
}

async function main() {
    initDB(); // Synchronous in SQLite wrapper

    const db = (await import("./db.ts")).getDB();
    // Load existing codes to skip
    console.log("Checking existing items...");
    const existing = new Set<string>();
    for (const [code] of db.query("SELECT code FROM gibber_dictionary")) {
        existing.add(code as string);
    }
    console.log(`Found ${existing.size} existing items. Resuming...`);

    const generator = generatePermutations();
    let batch: string[] = [];
    let count = 0;
    let batchesProcessed = 0;

    console.log("Starting population...");

    for (const code of generator) {
        if (existing.has(code)) continue;

        if (LIMIT !== -1 && count >= LIMIT) break;

        batch.push(code);

        if (batch.length >= BATCH_SIZE) {
            await processBatch(batch);
            count += batch.length;
            batchesProcessed++;
            console.log(`Processed ${count} new items...`);
            batch = [];

            if (batchesProcessed % 50 === 0) {
                const mem = Deno.memoryUsage();
                console.log(`Memory: RSS=${(mem.rss / 1024 / 1024).toFixed(2)}MB, Heap=${(mem.heapUsed / 1024 / 1024).toFixed(2)}MB`);
                console.log("Taking a 10 second break...");
                await sleep(10000);
            }
        }
    }

    if (batch.length > 0) {
        await processBatch(batch);
        count += batch.length;
    }

    console.log(`Finished! Total new items: ${count}`);
}

async function processBatch(batch: string[]) {
    const MAX_RETRIES = 5;
    let attempt = 0;

    while (attempt < MAX_RETRIES) {
        try {
            const embeddings = await getEmbeddings(batch);
            const database = (await import("./db.ts")).getDB();

            database.transaction(() => {
                for (let i = 0; i < batch.length; i++) {
                    const blob = floatArrayToBlob(embeddings[i]);
                    database.query("INSERT OR REPLACE INTO gibber_dictionary (code, embedding) VALUES (?, ?)", [batch[i], blob]);
                }
            });
            return; // Success
        } catch (e) {
            attempt++;
            console.error(`Error processing batch (Attempt ${attempt}/${MAX_RETRIES}):`, e);
            if (attempt >= MAX_RETRIES) {
                console.error("Max retries reached. Exiting to prevent data loss.");
                Deno.exit(1);
            }
            const waitTime = Math.pow(2, attempt) * 1000;
            console.log(`Waiting ${waitTime}ms before retrying...`);
            await sleep(waitTime);
        }
    }
}

if (import.meta.main) {
    main();
}
