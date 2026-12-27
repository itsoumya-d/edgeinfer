// SPDX-License-Identifier: MIT
// The demo's logic without a browser: splitting, ranking, overlap, self-test.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import * as library from '../dist/index.mjs';
import { EXAMPLES, PASSAGES } from '../demo/passages.mjs';
import {
  MAX_WORDS, SELF_TEST, buildIndex, embeddingText, formatBytes, formatMs, judgeSelfTest, median, rank, sharedWords, splitPassages,
} from '../demo/core.mjs';

const words = (text) => text.split(/\s+/).filter(Boolean);

describe('splitPassages', () => {
  test('blank lines separate passages, single line breaks do not', () => {
    assert.deepEqual(splitPassages('One line\ncontinues here.\r\n\r\nAnother paragraph of text.'),
      ['One line continues here.', 'Another paragraph of text.']);
  });

  test('text without blank lines is split per line', () => {
    assert.deepEqual(splitPassages('Buy milk\nCall the plumber\nReturn library books'),
      ['Buy milk', 'Call the plumber', 'Return library books']);
  });

  test('a heading joins the paragraph below it', () => {
    assert.deepEqual(splitPassages('Refund policy\n\nMoney goes back to the card you used.'),
      ['Refund policy: Money goes back to the card you used.']);
  });

  test('long paragraphs are cut at sentence ends, within the word limit, losing nothing', () => {
    const sentence = (n) => `Sentence ${n} has exactly nine words in it now.`;
    const text = Array.from({ length: 40 }, (_, i) => sentence(i)).join(' ');
    const passages = splitPassages(text);
    assert.ok(passages.length > 1);
    for (const passage of passages) {
      assert.ok(words(passage).length <= MAX_WORDS);
      assert.match(passage, /^Sentence .* now\.$/, 'must start and end on a sentence');
    }
    assert.deepEqual(words(passages.join(' ')), words(text));
  });

  test('one endless sentence is still cut, losing nothing', () => {
    const text = Array.from({ length: 151 }, (_, i) => `w${i}`).join(' ');
    const passages = splitPassages(text);
    assert.deepEqual(passages.map((p) => words(p).length), [60, 60, 31]);
    assert.deepEqual(words(passages.join(' ')), words(text));
  });

  test('empty and whitespace-only text gives no passages', () => {
    assert.deepEqual(splitPassages(''), []);
    assert.deepEqual(splitPassages(' \n\n \t '), []);
  });
});

describe('built-in notes and examples', () => {
  test('forty notes with unique ids, each short enough for the model', () => {
    assert.equal(PASSAGES.length, 40);
    assert.equal(new Set(PASSAGES.map((p) => p.id)).size, 40);
    for (const passage of PASSAGES) assert.ok(words(embeddingText(passage)).length <= MAX_WORDS, passage.id);
  });

  for (const { question, answer } of EXAMPLES) {
    test(`"${question}" shares no word with its intended note`, () => {
      const passage = PASSAGES.find((p) => p.id === answer);
      assert.ok(passage, answer);
      assert.deepEqual(sharedWords(question, embeddingText(passage)), []);
    });
  }

  test('sharedWords finds exact words and shared beginnings, and skips common words', () => {
    assert.deepEqual(sharedWords('Why was my payment refused?', 'Paying again after a refusal. Payments settle.'), ['payment', 'refused']);
    assert.deepEqual(sharedWords('Can I do it?', 'You can do it if I can.'), []);
  });
});

describe('ranking through the library index', () => {
  const entries = ['a', 'b', 'c'].map((id) => ({ id, title: '', text: id }));

  test('orders by exact cosine similarity over every dimension', async () => {
    const embeddings = [[0, 1, 0, 0], [3, 4, 0, 0], [1, 0, 0, 0]].map((v) => Float32Array.from([...v, ...Array(380).fill(0)]));
    const index = await buildIndex(library, entries, embeddings);
    assert.equal(index.dimensions, 384);
    const ranked = rank(index, entries, Float32Array.from([2, 0, ...Array(382).fill(0)]));
    assert.deepEqual(ranked.map((r) => r.entry.id), ['c', 'b', 'a']);
    for (const [i, expected] of [1, 0.6, 0].entries()) assert.ok(Math.abs(ranked[i].score - expected) < 1e-6);
  });

  test('uses dimensions a 64-number short vector would miss', async () => {
    const late = (at) => { const v = new Float32Array(384); v[0] = 0.1; v[at] = 1; return v; };
    const index = await buildIndex(library, entries, [late(100), late(200), late(300)]);
    assert.equal(rank(index, entries, late(300))[0].entry.id, 'c');
  });
});

describe('self-test', () => {
  test('uses the sentences and figures from the Sentence Transformers documentation', () => {
    assert.deepEqual(SELF_TEST.sentences, ['The weather is lovely today.', "It's so sunny outside!", 'He drove to the stadium.']);
    assert.deepEqual(SELF_TEST.pairs.map((p) => p.published), [0.6660, 0.1046, 0.1411]);
    assert.equal(SELF_TEST.limit, 0.08);
  });

  test('passes at a difference of exactly 0.08 and fails just beyond it, in both directions', () => {
    assert.equal(judgeSelfTest([0.6660, 0.1046, 0.1411]).pass, true);
    assert.equal(judgeSelfTest([0.6660 - 0.08, 0.1046 + 0.08, 0.1411]).pass, true);
    const high = judgeSelfTest([0.6660, 0.1046 + 0.0801, 0.1411]);
    assert.equal(high.pass, false);
    assert.deepEqual(high.rows.map((r) => r.pass), [true, false, true]);
    assert.equal(judgeSelfTest([0.6660 - 0.0801, 0.1046, 0.1411]).pass, false);
  });

  test('a missing or non-numeric similarity is a fail, never a pass', () => {
    assert.equal(judgeSelfTest([NaN, 0.1046, 0.1411]).pass, false);
    assert.equal(judgeSelfTest([]).pass, false);
  });
});

test('number formatting', () => {
  assert.equal(median([5, 1, 3]), 3);
  assert.equal(median([4, 1, 2, 3]), 2.5);
  assert.ok(Number.isNaN(median([])));
  assert.equal(formatBytes(22972370), '23.0 MB');
  assert.equal(formatBytes(711661), '712 kB');
  assert.equal(formatMs(8.234), '8.2 ms');
  assert.equal(formatMs(83.4), '83 ms');
  assert.equal(formatMs(2345), '2.3 s');
});
