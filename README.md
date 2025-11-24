# Gibber

Gibber is a "latent language" project that explores text compression and translation using vector embeddings and semantic pruning.

## Features

- **Four Letter Compression**: Compresses text into 4-letter permutations based on semantic similarity.
- **Token Pruning**: Reduces token count while maintaining semantic meaning using Beam Search and Vertex AI.
- **Deno & DuckDB/SQLite**: Built with Deno and uses a local database for vector storage.

## Setup

1.  Ensure you have [Deno](https://deno.land/) installed.
2.  Install dependencies (if any specific setup is needed).

## Usage

Run the main scripts via Deno:

\`\`\`bash
deno run -A src/four_letter_decode.ts
deno run -A src/token_pruning.ts
\`\`\`
