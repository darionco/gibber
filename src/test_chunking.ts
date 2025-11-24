import { splitIntoSentences } from "./to_gibber.ts";

const phrases = [
    "un perro muy grande y un gato muy chico",
    "a dark alley at nigth is the most dangerous place for a racoon to be, the bars are about to close",
    "I have 25 apples in a basket",
    "The red car stopped and the blue truck continued"
];

async function runTests() {
    console.log("Testing 'expanded' chunking mode...\n");

    for (const phrase of phrases) {
        console.log(`--- Input: "${phrase}" ---`);
        try {
            const chunks = await splitIntoSentences(phrase, 'expanded');
            console.log("Chunks:");
            chunks.forEach(c => console.log(`  - "${c}"`));
        } catch (e) {
            console.error("Error:", e);
        }
        console.log("\n");
    }
}

if (import.meta.main) {
    runTests();
}
