// SPDX-License-Identifier: MIT
// BERT-uncased tokenization rules, as all-MiniLM-L6-v2's tokenizer.json asks for.
//
// The ids below are written from memory of the public bert-base-uncased
// vocabulary (30,522 entries). That file is not in this repository, so these
// tests prove the splitting, normalization and lookup rules, not that each id is
// the published one. demo/ checks that end to end against the real tokenizer.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Tokenizer } from '../dist/index.mjs';
import { miniLmTokenizerJson } from './fixtures/synthetic-minilm.mjs';

const vocab = {
  '!': 999, "'": 1005, '+': 1009, '.': 1012, '=': 1027, s: 1055, 世: 1745, 界: 1957,
  the: 1996, to: 2000, he: 2002, is: 2003, it: 2009, so: 2061, today: 2651, outside: 2648,
  weather: 4633, stadium: 3346, drove: 5225, cafe: 7668, lovely: 8403, sunny: 11559,
  a: 1037, b: 1038, token: 19204, '##ization': 3989, '##izer': 17629,
};
const tokenizer = Tokenizer.fromJSON(miniLmTokenizerJson(vocab));
const ids = (text) => Array.from(tokenizer.encode(text).inputIds);

test('the three self-test sentences of the demo', () => {
  assert.deepEqual(ids('The weather is lovely today.'), [101, 1996, 4633, 2003, 8403, 2651, 1012, 102]);
  assert.deepEqual(ids("It's so sunny outside!"), [101, 2009, 1005, 1055, 2061, 11559, 2648, 999, 102]);
  assert.deepEqual(ids('He drove to the stadium.'), [101, 2002, 5225, 2000, 1996, 3346, 1012, 102]);
});

test('strip_accents: null follows lowercase, in composed and decomposed form', () => {
  assert.deepEqual(ids('Café'), [101, 7668, 102]);
  assert.deepEqual(ids('CAFE\u0301'), [101, 7668, 102]);
});

test('strip_accents: false keeps accents', () => {
  const json = miniLmTokenizerJson({ café: 5, cafe: 6 });
  json.normalizer.strip_accents = false;
  assert.deepEqual(Array.from(Tokenizer.fromJSON(json).encode('Café').inputIds), [101, 5, 102]);
});

test('clean_text drops control and zero-width characters and unifies whitespace', () => {
  assert.deepEqual(ids('to\u200bday\u0000\ufffd\u00a0is\t\r\nit'), [101, 2651, 2003, 2009, 102]);
});

test('handle_chinese_chars separates ideographs', () => {
  assert.deepEqual(ids('the世界'), [101, 1996, 1745, 1957, 102]);
});

test('ASCII symbols split words even when Unicode does not call them punctuation', () => {
  assert.deepEqual(ids('a+b=b'), [101, 1037, 1009, 1038, 1027, 1038, 102]);
});

test('WordPiece continues with ## pieces, and an unmatched word is exactly one [UNK]', () => {
  assert.deepEqual(ids('tokenization tokenizer'), [101, 19204, 3989, 19204, 17629, 102]);
  assert.deepEqual(ids('tokenqqq today'), [101, 100, 2651, 102]);
  assert.deepEqual(ids('🙂 today'), [101, 100, 2651, 102]);
  assert.deepEqual(ids('a'.repeat(101)), [101, 100, 102]);
});

test('truncation keeps [CLS] and [SEP] within the 128 tokens the file declares', () => {
  const out = ids(Array(400).fill('the').join(' '));
  assert.equal(out.length, 128);
  assert.equal(out[0], 101);
  assert.equal(out.at(-1), 102);
});

test('an incomplete BertNormalizer is still rejected', () => {
  const json = miniLmTokenizerJson(vocab);
  delete json.normalizer.clean_text;
  assert.throws(() => Tokenizer.fromJSON(json), /Unsupported tokenizer normalizer/);
  assert.throws(() => Tokenizer.fromJSON(null), /must be an object/);
});
