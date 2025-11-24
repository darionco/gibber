/// <reference lib="deno.ns" />
import { getEmbeddings, generateText } from "./vertex.ts";
import { getDB, blobToFloatArray } from "./four_letter_db.ts";

// Helper to calculate cosine similarity
function cosineSimilarity(a: Float32Array, b: Float32Array): number {
    let dotProduct = 0;
    let normA = 0;
    let normB = 0;
    for (let i = 0; i < a.length; i++) {
        dotProduct += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

export type ChunkingMode = 'atomic' | 'granular' | 'hybrid' | 'expanded';

export async function splitIntoSentences(text: string, mode: ChunkingMode): Promise<string[]> {
    let prompt = "";

    if (mode === 'atomic') {
        prompt = `
        Split the following text into a list of SHORT, SEMANTICALLY MEANINGFUL phrases.
        Break the text down into granular concepts.
        
        Constraint 1: Keep phrases SHORT (2-5 words ideally).
        Constraint 2: Each phrase must stand alone and hold meaning.
        Constraint 3: DO NOT REPEAT INFORMATION. Each phrase must capture a UNIQUE aspect of the sentence.
        
        For example: 
        "a large dog and a small cat" -> ["large dog", "small cat"]
        "rocks falling from the sky into a lake" -> ["rocks falling", "from the sky", "into a lake"]
        
        Return ONLY a JSON array of strings.
        
        Text: "${text}"
        `;
    } else if (mode === 'granular') {
        prompt = `
        Split the following text into a list of SHORT, SEMANTICALLY MEANINGFUL phrases.
        Break the text down into granular concepts.
        
        Constraint 1: Keep phrases SHORT (2-5 words ideally).
        Constraint 2: Each phrase must stand alone and hold meaning.
        Constraint 3: Extract as many distinct details as possible.
        Constraint 4: Avoid exact repetition, but SEMANTIC OVERLAP IS ALLOWED if it helps specific chunks stand alone.
        
        For example: 
        "a large dog and a small cat" -> ["large dog", "small cat"]
        "rocks falling from the sky into a lake" -> ["rocks falling", "falling from sky", "falling into lake"]
        
        Return ONLY a JSON array of strings.
        
        Text: "${text}"
        `;
    } else if (mode === 'hybrid') {
        prompt = `
        Split the text into phrases of ~8+ characters that form UNIQUE SEMANTIC UNITS. 
        
        Constraint 1: Output the chunk ALMOST INTACT from the original text.
        Constraint 2: Only add words if ABSOLUTELY NEEDED to make it a complete thought (e.g. re-adding a missing subject).
        Constraint 3: Do NOT explain the meaning. Use the original words as much as possible.
        Constraint 4: Include connectors like "and", "but", "or" if they are part of the flow.
        
        For example:
        "The old man sat on the bench and watched the birds" 
        -> ["The old man sat", "sat on the bench", "and watched the birds"]
        
        "She ran fast but missed the bus"
        -> ["She ran fast", "but she missed the bus"]
        
        "un perro muy grande y un gato muy chico"
        -> ["un perro muy grande", "y un gato muy chico"]
        
        Return ONLY a JSON array of strings.
        
        Text: "${text}"
        `;
    } else if (mode === 'expanded') {
        prompt = `
        Deconstruct the text into LITERAL components and EXPLICIT connectors.
        
        Constraint 1: Keep phrases LITERAL and simple. Do NOT use poetic or flowery language.
        Constraint 2: Isolate connectors and add their semantic function (e.g., "and" -> "and, union", "but" -> "but, contrast").
        Constraint 3: Keep concrete objects as they are (e.g., "basket" -> "basket").
        Constraint 4: Add context ONLY if it clarifies the relationship between chunks.
        
        Follow this pattern EXACTLY:
        
        "The red car stopped and the blue truck continued"
        -> ["The car", "red, color", "stopped", "and, simultaneous action", "the truck", "blue, color", "continued"]
        
        "I need a hammer or a screwdriver"
        -> ["I need", "a hammer", "or, alternative option", "a screwdriver"]
        
        Return ONLY a JSON array of strings.
        
        Text: "${text}"
        `;
    }

    const response = await generateText(prompt);
    try {
        // Clean up response if it contains markdown code blocks
        const cleanResponse = response.replace(/```json/g, "").replace(/```/g, "").trim();
        return JSON.parse(cleanResponse);
    } catch (e) {
        console.error("Failed to parse LLM response:", response);
        throw e;
    }
}

async function verifySentences(original: string, sentences: string[]): Promise<{ valid: boolean; reason?: string }> {
    const prompt = `
    I will provide an original text and a list of sentences derived from it.
    Your task is to determine if the list of sentences accurately and completely reconstructs the meaning of the original text.
    
    Original: "${original}"
    Sentences: ${JSON.stringify(sentences)}
    
    Return a JSON object with the following format:
    {
        "valid": boolean,
        "reason": "string explanation of why it is valid or invalid"
    }
    `;

    const response = (await generateText(prompt)).trim();
    try {
        const cleanResponse = response.replace(/```json/g, "").replace(/```/g, "").trim();
        return JSON.parse(cleanResponse);
    } catch (e) {
        console.error("Failed to parse verification response:", response);
        return { valid: false, reason: "Failed to parse verification response" };
    }
}

function findClosestGibber(embedding: number[]): string {
    const db = getDB();
    const query = db.prepareQuery("SELECT code, embedding FROM gibber_dictionary");
    let maxSim = -1;
    let bestCode = "????";

    const target = new Float32Array(embedding);

    for (const row of query.iter()) {
        const code = row[0] as string;
        const blob = row[1] as Uint8Array;

        if (!blob) {
            continue;
        }

        const vec = blobToFloatArray(blob);
        const sim = cosineSimilarity(target, vec);
        if (sim > maxSim) {
            maxSim = sim;
            bestCode = code;
        }
    }

    query.finalize();
    return bestCode;
}

export async function translate(text: string, mode: ChunkingMode = 'atomic'): Promise<string> {
    console.log(`Translating (${mode})...`);

    // Split text into paragraphs to avoid hitting LLM token limits
    const paragraphs = text.split(/\n\n+/);
    let allSentences: string[] = [];

    console.log(`Split input into ${paragraphs.length} paragraphs.`);

    for (const [index, paragraph] of paragraphs.entries()) {
        if (!paragraph.trim()) continue;
        console.log(`Processing paragraph ${index + 1}/${paragraphs.length}...`);
        const sentences = await splitIntoSentences(paragraph, mode);
        allSentences = allSentences.concat(sentences);
    }

    console.log(`Total sentences extracted: ${allSentences.length}`);
    // console.log("Initial split:", allSentences); // Too verbose for large files

    // Verification is skipped for flow control as per previous decision, but we could log it if needed.
    // For now, we trust the mode-specific prompting.

    console.log("Generating embeddings for sentences...");
    const embeddings = await getEmbeddings(allSentences);

    const gibberWords: string[] = [];
    for (const emb of embeddings) {
        const word = findClosestGibber(emb);
        gibberWords.push(word);
    }

    // Deduplication for granular mode
    let finalWords = gibberWords;
    if (mode === 'granular') {
        finalWords = gibberWords.filter((word, index) => word !== gibberWords[index - 1]);
    }

    const result = finalWords.join(" ");
    // console.log("Gibber translation:", result); // Too verbose
    return result;
}

async function main() {
    const args = Deno.args;
    let mode: ChunkingMode = 'atomic';
    let fileArgs: string[] = [];

    // Parse arguments
    for (let i = 0; i < args.length; i++) {
        if (args[i] === '--mode' && i + 1 < args.length) {
            mode = args[i + 1] as ChunkingMode;
            i++; // Skip next arg
        } else {
            fileArgs.push(args[i]);
        }
    }

    if (fileArgs.length < 2) {
        console.error("Usage: deno run -A src/to_gibber.ts <input_file> <output_file> [--mode <mode>]");
        Deno.exit(1);
    }

    const inputFile = fileArgs[0];
    const outputFile = fileArgs[1];

    try {
        const text = await Deno.readTextFile(inputFile);
        if (!text.trim()) {
            console.error("Input file is empty.");
            Deno.exit(1);
        }

        console.log(`Reading from ${inputFile}...`);
        const translation = await translate(text, mode);

        console.log(`Writing to ${outputFile}...`);
        await Deno.writeTextFile(outputFile, translation);
        console.log("Done!");

    } catch (e) {
        console.error(`Error processing file: ${e}`);
        Deno.exit(1);
    }
}

if (import.meta.main) {
    main();
}
