import fs from "fs";
import path from "path";

const DATA_DIR = path.resolve(process.cwd(), "public/data/edgar");

export interface EdgarFiler {
  cik: number;
  name: string;
  sic: number;
  form: string;
  period: string;
  itemCount: number;
}

export interface EdgarLineItem {
  line: number;
  stmt: string;
  tag: string;
  plabel: string;
}

// Singleton cache for the index (603KB, loaded once)
let edgarIndex: EdgarFiler[] | null = null;

export function getEdgarIndex(): EdgarFiler[] {
  if (!edgarIndex) {
    const raw = fs.readFileSync(path.join(DATA_DIR, "index.json"), "utf-8");
    edgarIndex = JSON.parse(raw);
  }
  return edgarIndex!;
}

export function getEdgarFiling(cik: number): EdgarLineItem[] {
  const filePath = path.join(DATA_DIR, `${cik}.json`);
  if (!fs.existsSync(filePath)) {
    return [];
  }
  const raw = fs.readFileSync(filePath, "utf-8");
  return JSON.parse(raw);
}

export function searchEdgarCompanies(
  query: string,
  limit: number = 20
): EdgarFiler[] {
  const index = getEdgarIndex();
  const q = query.toLowerCase();
  return index
    .filter((f) => f.name.toLowerCase().includes(q))
    .slice(0, limit);
}
