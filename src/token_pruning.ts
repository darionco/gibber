import { computeTokens, getEmbeddings } from "./vertex.ts";

// Helper to calculate cosine similarity
function cosineSimilarity(a: number[], b: number[]): number {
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

export interface SentencePart {
    content: string;
    pre: string;
    post: string;
    raw: string;
}

export async function splitIntoSentences(text: string): Promise<SentencePart[]> {
    const segmenter = new Intl.Segmenter("en", { granularity: "sentence" });
    const segments = segmenter.segment(text);

    return Array.from(segments).map(s => {
        const raw = s.segment;
        const match = raw.match(/^(\s*)(.*?)(\s*)$/s);
        if (!match) return { content: raw.trim(), pre: "", post: "", raw };

        return {
            pre: match[1],
            content: match[2],
            post: match[3],
            raw: raw
        };
    }).filter(s => s.content.length > 0);
}

interface PruningState {
    tokens: string[];
    text: string;
    similarity: number;
}

export async function pruneSentence(sentence: string, threshold: number = 0.95, minTokens: number = 2): Promise<string> {
    console.log(`Pruning sentence: "${sentence}"`);

    // 1. Get initial tokens and embedding
    const { tokens } = await computeTokens(sentence);
    if (tokens.length <= minTokens) return sentence;

    const [originalEmbedding] = await getEmbeddings([sentence]);

    let currentStates: PruningState[] = [{
        tokens: tokens,
        text: sentence,
        similarity: 1.0
    }];

    let bestState = currentStates[0];

    // Beam Search
    const BEAM_WIDTH = 5;

    while (currentStates.length > 0) {
        const nextStates: PruningState[] = [];
        const processedTexts = new Set<string>();

        for (const state of currentStates) {
            // If we reached min tokens, stop this branch
            if (state.tokens.length <= minTokens) continue;

            // Generate neighbors by removing 1 token
            for (let i = 0; i < state.tokens.length; i++) {
                const newTokens = [...state.tokens.slice(0, i), ...state.tokens.slice(i + 1)];
                // Reconstruct text (simple join for now, might need better detokenization if tokens have spaces)
                // Gemini tokens usually include spaces (e.g. " hello").
                // We'll just join them.
                const newText = newTokens.join("").trim(); // Tokens often have leading spaces

                if (processedTexts.has(newText)) continue;
                processedTexts.add(newText);

                // Calculate embedding and similarity
                // We batch these requests ideally, but for now let's do one by one or small batches
                // To optimize, we should collect all candidates and batch embed them.
            }
        }

        // Optimization: Collect all unique candidates from all states in this layer
        const candidates: { tokens: string[], text: string }[] = [];
        const candidateTexts = new Set<string>();

        for (const state of currentStates) {
            if (state.tokens.length <= minTokens) continue;
            for (let i = 0; i < state.tokens.length; i++) {
                const newTokens = [...state.tokens.slice(0, i), ...state.tokens.slice(i + 1)];
                const newText = newTokens.join(""); // Join without extra space, assuming tokens carry spacing

                if (!candidateTexts.has(newText) && newText.trim().length > 0) {
                    candidateTexts.add(newText);
                    candidates.push({ tokens: newTokens, text: newText });
                }
            }
        }

        if (candidates.length === 0) break;

        // Batch embed candidates
        // Note: getEmbeddings handles batching internally now (chunks of 50)
        const candidateEmbeddings = await getEmbeddings(candidates.map(c => c.text));

        const validNextStates: PruningState[] = [];

        for (let i = 0; i < candidates.length; i++) {
            const candidate = candidates[i];
            const embedding = candidateEmbeddings[i];
            const similarity = cosineSimilarity(originalEmbedding, embedding);

            // console.log(`  Candidate: "${candidate.text}" (Similarity: ${similarity.toFixed(4)})`);

            if (similarity >= threshold) {
                validNextStates.push({
                    tokens: candidate.tokens,
                    text: candidate.text,
                    similarity: similarity
                });
            }
        }

        // Sort by similarity (descending) and keep top BEAM_WIDTH
        // Or maybe prefer shorter length?
        // We are exploring layer by layer (length N, N-1, ...).
        // So within this layer, all have same length (roughly).
        // So we assume higher similarity is better.
        validNextStates.sort((a, b) => b.similarity - a.similarity);

        currentStates = validNextStates.slice(0, BEAM_WIDTH);

        if (currentStates.length > 0) {
            // Update best state found so far (shortest valid state)
            // Since we are going down in length, the latest valid state is the shortest.
            bestState = currentStates[0];
        } else {
            // No valid states in this layer, stop.
            break;
        }

        console.log(`Layer length ${currentStates[0]?.tokens.length}: Best similarity ${currentStates[0]?.similarity.toFixed(4)} | ${currentStates[0]?.text}`);
    }

    return bestState.text;
}
