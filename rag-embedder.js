
import dotenv from "dotenv";
dotenv.config();
import fs from "fs";
import { OpenAI } from "openai";

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

// 1. Load and chunk wiki pages
function loadChunks(files) {
  return files.flatMap((file, i) => {
    const paragraphs = fs.readFileSync(file, "utf8").split(/\n\s*\n/).filter(p => p.trim());
    const chunks = [];
    // First chunk: concatenate first 3 paragraphs (or fewer if not enough)
    const summary = paragraphs.slice(0, 3).join("\n\n");
    if (summary.trim()) {
      chunks.push({ id: `${i + 1}-1`, text: summary });
    }
    // Remaining chunks: one paragraph each
    for (let j = 3; j < paragraphs.length; j++) {
      chunks.push({ id: `${i + 1}-${j - 1 + 1}`, text: paragraphs[j] });
    }
    return chunks;
  });
}

const EMBEDDINGS_PATH = "danin-embeddings.json";
const wikiChunks = loadChunks(["David Yellin.txt", "Ezra Danin.txt", "Yechezkel Danin.txt"]);

// 2. Embed chunks and save/load from disk
async function embedChunks(chunks) {
  // Try to load embeddings from disk
  if (fs.existsSync(EMBEDDINGS_PATH)) {
    console.log('✅..loading embeddings from disk');
    const loaded = JSON.parse(fs.readFileSync(EMBEDDINGS_PATH, "utf8"));
    // Check if loaded matches current chunks
    if (loaded.length === chunks.length && loaded.every((c, i) => c.id === chunks[i].id)) {
      return loaded;
    }
  }
  // Otherwise, compute and save
  const embeddingModel = process.env.OPENAI_EMBEDDING_MODEL || 'text-embedding-3-small';
  const embedded = await Promise.all(chunks.map(async chunk => {
    const embedding = await openai.embeddings.create({ input: chunk.text, model: embeddingModel });
    return { ...chunk, embedding: embedding.data[0].embedding };
  }));
  fs.writeFileSync(EMBEDDINGS_PATH, JSON.stringify(embedded, null, 2));
  console.log('✅..embeddings saved to disk');
  return embedded;
}

// 3. Retrieve relevant chunks
function cosine(a, b) {
  return a.reduce((sum, ai, i) => sum + ai * b[i], 0) /
    (Math.sqrt(a.reduce((sum, ai) => sum + ai * ai, 0)) * Math.sqrt(b.reduce((sum, bi) => sum + bi * bi, 0)));
}

async function retrieve(query, embeddedChunks) {
  const embeddingModel = process.env.OPENAI_EMBEDDING_MODEL || 'text-embedding-3-small';
  const queryEmbedding = (await openai.embeddings.create({ input: query, model: embeddingModel})).data[0].embedding;
  return embeddedChunks
    .map(chunk => ({ ...chunk, score: cosine(queryEmbedding, chunk.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 2); // top 2 chunks
}

// 4. Generate answer
async function generateAnswer(query, contextChunks) {
  const context = contextChunks.map(c => c.text).join("\n---\n");
  const completion = await openai.chat.completions.create({
    model: "gpt-4o-mini",
    messages: [
      { role: "system", content: "You are a helpful assistant using retrieved wiki context." },
      { role: "user", content: `Context:\n${context}\n\nQuestion: ${query}` }
    ]
  });
  return completion.choices[0].message.content;
}

// 5. Main
(async () => {
  const embeddedChunks = await embedChunks(wikiChunks);
  const query = "Who is Alon Danin?";
  const relevantChunks = await retrieve(query, embeddedChunks);
  const answer = await generateAnswer(query, relevantChunks);
  console.log("Answer:", answer);
})();