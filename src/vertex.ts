import { VertexAI } from "@google-cloud/vertexai";

// Initialize Vertex AI
const project = Deno.env.get("GOOGLE_CLOUD_PROJECT") || "league-internal-genai";
const location = "us-central1";

const vertexAI = new VertexAI({ project: project, location: location });

// User requested "gemini-embedding-001"
const MODEL_NAME = "gemini-embedding-001";

export async function getEmbeddings(texts: string[]) {
    // Fallback to REST API since SDK method is missing

    // Get access token
    // @ts-ignore
    const authClient = vertexAI.googleAuth;
    const token = await authClient.getAccessToken();

    if (!token) {
        throw new Error("Failed to get access token");
    }

    const endpoint = `https://${location}-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/publishers/google/models/${MODEL_NAME}:predict`;

    // Batching: The API supports batching in `instances`.
    // We split into chunks of 50 to avoid hitting limits.
    const BATCH_SIZE = 50;
    const allEmbeddings: number[][] = [];

    for (let i = 0; i < texts.length; i += BATCH_SIZE) {
        const chunk = texts.slice(i, i + BATCH_SIZE);
        const instances = chunk.map(text => ({
            content: text,
            task_type: "RETRIEVAL_DOCUMENT"
        }));

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 120000); // 120s timeout per batch

        try {
            const response = await fetch(endpoint, {
                method: "POST",
                headers: {
                    "Authorization": `Bearer ${token}`,
                    "Content-Type": "application/json",
                    "Connection": "close" // Disable keep-alive to prevent pooling issues
                },
                body: JSON.stringify({
                    instances: instances
                }),
                signal: controller.signal
            });

            if (!response.ok) {
                const text = await response.text();
                throw new Error(`Vertex AI API Error: ${response.status} ${response.statusText} - ${text}`);
            }

            const data = await response.json();

            if (!data.predictions) {
                console.error("Unexpected response format:", data);
                throw new Error("No predictions in response");
            }

            const batchEmbeddings = data.predictions.map((p: any) => {
                if (p.embeddings && p.embeddings.values) {
                    return p.embeddings.values;
                }
                throw new Error("Unexpected prediction format");
            });

            allEmbeddings.push(...batchEmbeddings);

        } finally {
            clearTimeout(timeoutId);
        }
    }

    return allEmbeddings;
}

export async function generateText(prompt: string) {
    // Fallback to REST API
    // @ts-ignore
    const authClient = vertexAI.googleAuth;
    const token = await authClient.getAccessToken();

    if (!token) {
        throw new Error("Failed to get access token");
    }

    // Use gemini-2.5-pro
    const model = "gemini-2.5-pro";
    const endpoint = `https://${location}-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/publishers/google/models/${model}:generateContent`;

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 120000); // 120s timeout

    try {
        const response = await fetch(endpoint, {
            method: "POST",
            headers: {
                "Authorization": `Bearer ${token}`,
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                contents: [{ role: "user", parts: [{ text: prompt }] }],
                generationConfig: {
                    temperature: 0.2,
                    maxOutputTokens: 8192,
                }
            }),
            signal: controller.signal
        });

        if (!response.ok) {
            const text = await response.text();
            throw new Error(`Vertex AI API Error (generateText): ${response.status} ${response.statusText} - ${text}`);
        }

        const data = await response.json();

        if (!data.candidates || data.candidates.length === 0) {
            throw new Error("No candidates in response");
        }

        return data.candidates[0].content.parts[0].text;
    } finally {
        clearTimeout(timeoutId);
    }
}

export async function countTokens(text: string): Promise<number> {
    // @ts-ignore
    const authClient = vertexAI.googleAuth;
    const token = await authClient.getAccessToken();

    if (!token) {
        throw new Error("Failed to get access token");
    }

    const model = "gemini-2.5-pro";
    const endpoint = `https://${location}-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/publishers/google/models/${model}:countTokens`;

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout

    try {
        const response = await fetch(endpoint, {
            method: "POST",
            headers: {
                "Authorization": `Bearer ${token}`,
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                contents: [{ role: "user", parts: [{ text: text }] }]
            }),
            signal: controller.signal
        });

        if (!response.ok) {
            const text = await response.text();
            throw new Error(`Vertex AI API Error (countTokens): ${response.status} ${response.statusText} - ${text}`);
        }

        const data = await response.json();
        return data.totalTokens;
    } finally {
        clearTimeout(timeoutId);
    }
}

export async function computeTokens(text: string): Promise<{ tokens: string[], tokenIds: string[] }> {
    // @ts-ignore
    const authClient = vertexAI.googleAuth;
    const token = await authClient.getAccessToken();

    if (!token) {
        throw new Error("Failed to get access token");
    }

    const model = "gemini-2.5-pro";
    const endpoint = `https://${location}-aiplatform.googleapis.com/v1/projects/${project}/locations/${location}/publishers/google/models/${model}:computeTokens`;

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000); // 30s timeout

    try {
        const response = await fetch(endpoint, {
            method: "POST",
            headers: {
                "Authorization": `Bearer ${token}`,
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                contents: [{ role: "user", parts: [{ text: text }] }]
            }),
            signal: controller.signal
        });

        if (!response.ok) {
            const text = await response.text();
            throw new Error(`Vertex AI API Error (computeTokens): ${response.status} ${response.statusText} - ${text}`);
        }

        const data = await response.json();
        if (!data.tokensInfo || data.tokensInfo.length === 0) {
            throw new Error("No tokens info in response");
        }

        const info = data.tokensInfo[0];
        const tokens = info.tokens.map((t: string) => atob(t));
        const tokenIds = info.tokenIds;

        return { tokens, tokenIds };
    } finally {
        clearTimeout(timeoutId);
    }
}

export { vertexAI };
