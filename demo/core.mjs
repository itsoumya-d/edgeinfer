// SPDX-License-Identifier: MIT
// The parts of the demo that need no browser: splitting text, ranking through
// EdgeInfer's index, the word-overlap note and the self-test arithmetic.

/** Passages stay well under the model's limit of 128 word pieces. */
export const MAX_WORDS = 60;
export const MAX_PASSAGES = 200;

const wordsOf = (text) => text.split(/\s+/).filter(Boolean);

/** Cut after sentence-ending punctuation that is followed by whitespace. */
function sentencesOf(paragraph) {
  const sentences = [];
  const boundary = /[.!?…。！？]+["'”’)\]]*\s+/g;
  let start = 0;
  for (let match = boundary.exec(paragraph); match; match = boundary.exec(paragraph)) {
    sentences.push(paragraph.slice(start, boundary.lastIndex).trim());
    start = boundary.lastIndex;
  }
  if (start < paragraph.length) sentences.push(paragraph.slice(start).trim());
  return sentences.filter(Boolean);
}

/**
 * Split pasted text into passages. Blank lines separate passages; text without
 * any blank line is split per line. Short headings join the paragraph after
 * them, and long paragraphs are cut at sentence ends. No word is dropped.
 */
export function splitPassages(text, { maxWords = MAX_WORDS } = {}) {
  const clean = text.replace(/\r\n?/g, '\n').trim();
  if (!clean) return [];
  const blocks = clean.split(/\n\s*\n/.test(clean) ? /\n\s*\n/ : /\n/)
    .map((block) => block.replace(/\s+/g, ' ').trim())
    .filter(Boolean);

  const paragraphs = [];
  let heading = '';
  for (const block of blocks) {
    const isHeading = wordsOf(block).length <= 6 && !/[.!?…。！？:;,]["'”’)\]]*$/.test(block);
    if (isHeading) {
      if (heading) paragraphs.push(heading); // A list of short lines, not a heading.
      heading = block;
    } else if (heading) {
      paragraphs.push(`${heading}: ${block}`);
      heading = '';
    } else {
      paragraphs.push(block);
    }
  }
  if (heading) paragraphs.push(heading);

  const passages = [];
  for (const paragraph of paragraphs) {
    let current = [];
    const flush = () => {
      if (current.length) passages.push(current.join(' '));
      current = [];
    };
    for (const sentence of sentencesOf(paragraph)) {
      const words = wordsOf(sentence);
      if (current.length + words.length > maxWords) flush();
      while (words.length > maxWords) passages.push(words.splice(0, maxWords).join(' '));
      current.push(...words);
    }
    flush();
  }
  return passages;
}

/** What the model reads for a passage: its title, when it has one, and its text. */
export const embeddingText = (entry) => (entry.title ? `${entry.title}. ${entry.text}` : entry.text);

/**
 * Put embeddings into EdgeInfer's index. The class also offers a two-stage
 * search on shortened vectors; all-MiniLM-L6-v2 was not trained for that, so
 * this demo uses only the exact scan over all 384 dimensions.
 */
export async function buildIndex(library, entries, embeddings) {
  const index = new library.MatryoshkaIndex({ dimensions: embeddings[0].length });
  await index.build(entries.map((entry, i) => ({ id: entry.id, text: embeddingText(entry), embedding: embeddings[i] })));
  return index;
}

/** Every entry with its cosine similarity to the query, best first. */
export function rank(index, entries, queryEmbedding) {
  return index
    .exactSearchAtDimension(queryEmbedding, index.dimensions, entries.length)
    .map(({ index: row, score }) => ({ entry: entries[row], score }));
}

const STOP_WORDS = new Set(('a about after all also an and any anymore are as at be because been before being but by can cannot '
  + 'could did do does doing down each every few for from get go going had has have having he her here hers him his how i if in '
  + 'into is it its just me more most my never no nor not now of off on once only or other our out over own please she should so '
  + 'some still such than that the their them then there these they this those through to too under until up us very was we were '
  + 'what when where which while who why will with would you your s t m re ve ll d don can couldn didn doesn isn won wouldn').split(' '));

const contentWords = (text) => [...new Set(
  (text.toLowerCase().normalize('NFKD').match(/[\p{L}\p{N}]+/gu) ?? []).filter((word) => !STOP_WORDS.has(word)))];

/** Same word, or the same five-letter beginning, so "paying" and "payment" do not count as different by accident. */
function sameWord(a, b) {
  if (a === b) return true;
  const [short, long] = a.length <= b.length ? [a, b] : [b, a];
  if (short.length >= 3 && long.startsWith(short)) return true;
  return short.length >= 5 && short.slice(0, 5) === long.slice(0, 5);
}

/** Words of the question that also occur in the passage, common words left out. */
export function sharedWords(question, passage) {
  const inPassage = contentWords(passage);
  return contentWords(question).filter((word) => inPassage.some((other) => sameWord(word, other)));
}

/**
 * Similarities printed in the Sentence Transformers documentation for
 * all-MiniLM-L6-v2 at full precision. The demo runs the 8-bit version, so small
 * differences are expected.
 */
export const SELF_TEST = {
  sentences: ['The weather is lovely today.', "It's so sunny outside!", 'He drove to the stadium.'],
  pairs: [
    { a: 0, b: 1, published: 0.6660 },
    { a: 0, b: 2, published: 0.1046 },
    { a: 1, b: 2, published: 0.1411 },
  ],
  limit: 0.08,
};

/** Compare measured similarities, in the order of SELF_TEST.pairs, with the published ones. */
export function judgeSelfTest(measured) {
  const rows = SELF_TEST.pairs.map(({ a, b, published }, i) => {
    const value = measured[i];
    const difference = value - published;
    return {
      first: SELF_TEST.sentences[a],
      second: SELF_TEST.sentences[b],
      published,
      measured: value,
      difference,
      // Rounded so that a difference of exactly 0.08 is not failed by floating point.
      pass: Number.isFinite(difference) && Math.round(Math.abs(difference) * 1e6) / 1e6 <= SELF_TEST.limit,
    };
  });
  return { rows, pass: rows.every((row) => row.pass) };
}

/** Embed the three sentences and score them through the same index the search uses. */
export async function runSelfTest(library, model) {
  const entries = SELF_TEST.sentences.map((text, i) => ({ id: String(i), text }));
  const embeddings = [];
  for (const { text } of entries) embeddings.push(await model.embed(text));
  const index = await buildIndex(library, entries, embeddings);
  const similarity = ({ a, b }) => rank(index, entries, embeddings[a]).find(({ entry }) => entry.id === String(b)).score;
  return judgeSelfTest(SELF_TEST.pairs.map(similarity));
}

export function median(values) {
  if (values.length === 0) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

export const formatBytes = (bytes) => (bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.round(bytes / 1e3)} kB`);
export const formatMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(ms < 10 ? 1 : 0)} ms`);
