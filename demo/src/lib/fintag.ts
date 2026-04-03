import fs from "fs";
import path from "path";

const DATA_DIR = path.resolve(process.cwd(), "public/data");

const VOCAB_PATH = path.join(DATA_DIR, "fintag_tag_vocab.json");
const ATTRS_PATH = path.join(DATA_DIR, "fintag_tag_attrs.json");

let tagVocab: string[] | null = null;
let tagAttrs: Record<string, TagAttrs> | null = null;

interface TagAttrs {
  balance: "credit" | "debit" | "none";
  type: string;
  measure: string;
  period_type: "instant" | "duration";
}

export function getTagVocab(): string[] {
  if (!tagVocab) {
    tagVocab = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf-8"));
  }
  return tagVocab!;
}

export function getTagAttrs(): Record<string, TagAttrs> {
  if (!tagAttrs) {
    if (fs.existsSync(ATTRS_PATH)) {
      tagAttrs = JSON.parse(fs.readFileSync(ATTRS_PATH, "utf-8"));
    } else {
      tagAttrs = {};
    }
  }
  return tagAttrs!;
}

function camelToWords(tag: string): string {
  const words: string[] = [];
  let current = "";
  for (const ch of tag) {
    if (ch >= "A" && ch <= "Z" && current.length > 0) {
      words.push(current);
      current = ch.toLowerCase();
    } else {
      current += ch.toLowerCase();
    }
  }
  if (current) words.push(current);
  return words.join(" ");
}

function similarity(a: string, b: string): number {
  // Simple character-level similarity (Dice coefficient on bigrams)
  if (a.length < 2 || b.length < 2) return 0;
  const bigramsA = new Set<string>();
  for (let i = 0; i < a.length - 1; i++) bigramsA.add(a.slice(i, i + 2));
  const bigramsB = new Set<string>();
  for (let i = 0; i < b.length - 1; i++) bigramsB.add(b.slice(i, i + 2));
  let intersection = 0;
  for (const bg of bigramsA) {
    if (bigramsB.has(bg)) intersection++;
  }
  return (2 * intersection) / (bigramsA.size + bigramsB.size);
}

export interface TagPrediction {
  tag: string;
  score: number;
  method: string;
  // Multi-task attributes (enriched from tag_attrs.json)
  balance?: "credit" | "debit" | "none";
  type?: string;
  measure?: string;
  period_type?: "instant" | "duration";
}

export function predictTag(
  lineItem: string,
  topK: number = 5
): TagPrediction[] {
  const vocab = getTagVocab();
  const attrs = getTagAttrs();
  const query = lineItem.toLowerCase();

  const scores: { tag: string; score: number }[] = vocab.map((tag) => {
    const s1 = similarity(query, tag.toLowerCase());
    const s2 = similarity(query, camelToWords(tag));
    return { tag, score: Math.max(s1, s2) };
  });

  scores.sort((a, b) => b.score - a.score);
  return scores.slice(0, topK).map((s) => {
    const tagAttr = attrs[s.tag];
    return {
      tag: s.tag,
      score: Math.round(s.score * 1000) / 1000,
      method: "fuzzy",
      balance: tagAttr?.balance,
      type: tagAttr?.type,
      measure: tagAttr?.measure,
      period_type: tagAttr?.period_type,
    };
  });
}

export const STMT_NAMES: Record<string, string> = {
  BS: "Balance Sheet",
  IS: "Income Statement",
  CF: "Cash Flow Statement",
  EQ: "Stockholders' Equity",
  CI: "Comprehensive Income",
};
