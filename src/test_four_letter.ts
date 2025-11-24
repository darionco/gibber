import { translate, ChunkingMode } from "./four_letter_encode.ts";
import { countTokens, getEmbeddings } from "./vertex.ts";

const phrases = [
    "hello world",
    "un perro muy grande y un gato muy chico",
    "rocks falling from the sky into a lake",
    "a dark alley at nigth is the most dangerous place for a racoon to be, the bars are about to close",
    "I have 25 apples in a basket",
    "if the universe is infinite, how come my love for my wife is bigger than the infinite?"
];

const modes: ChunkingMode[] = ['atomic', 'granular', 'hybrid', 'expanded'];

function cosineSimilarity(a: number[], b: number[]): number {
    if (a.length !== b.length) return 0;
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

async function runTests() {
    const results: Record<string, Record<ChunkingMode, { translation: string, charCompression: string, originalTokens: string, gibberTokens: string, tokenRatio: string, similarity: string }>> = {};

    for (const phrase of phrases) {
        // @ts-ignore
        results[phrase] = {};

        // Get original metrics once
        const originalTokens = await countTokens(phrase);
        const [originalEmbedding] = await getEmbeddings([phrase]);

        for (const mode of modes) {
            console.log(`\n--- Testing "${phrase}" with mode: ${mode} ---`);
            try {
                const translation = await translate(phrase, mode);

                // Calculate metrics
                const gibberTokens = await countTokens(translation);
                const [gibberEmbedding] = await getEmbeddings([translation]);

                const charCompression = (1 - (translation.length / phrase.length)).toFixed(2);
                const tokenRatio = (gibberTokens / originalTokens).toFixed(2);
                const similarity = cosineSimilarity(originalEmbedding, gibberEmbedding).toFixed(3);

                results[phrase][mode] = {
                    translation,
                    charCompression,
                    originalTokens: originalTokens.toString(),
                    gibberTokens: gibberTokens.toString(),
                    tokenRatio,
                    similarity
                };
            } catch (e) {
                console.error(e);
                results[phrase][mode] = { translation: "ERROR", charCompression: "N/A", originalTokens: "N/A", gibberTokens: "N/A", tokenRatio: "N/A", similarity: "N/A" };
            }
        }
    }

    console.log("\n\n# Comparative Results\n");

    for (const phrase of phrases) {
        console.log(`\n## Phrase: "${phrase}"`);
        console.log("| Mode | Translation | Char Comp. | Token Ratio (Gib/Orig) | Cosine Sim. |");
        console.log("|---|---|---|---|---|");
        for (const mode of modes) {
            const r = results[phrase][mode];
            console.log(`| ${mode} | ${r.translation} | ${r.charCompression} | ${r.gibberTokens}/${r.originalTokens} (${r.tokenRatio}) | ${r.similarity} |`);
        }
    }
}

if (import.meta.main) {
    runTests();
}
