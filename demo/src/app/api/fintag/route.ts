import { NextRequest, NextResponse } from "next/server";
import { predictTag } from "@/lib/fintag";

export async function GET(req: NextRequest) {
  const line = req.nextUrl.searchParams.get("line");
  const topK = parseInt(req.nextUrl.searchParams.get("topK") ?? "5", 10);

  if (!line) {
    return NextResponse.json({ error: "Missing ?line= parameter" }, { status: 400 });
  }

  const predictions = predictTag(line, topK);
  return NextResponse.json({ line, predictions });
}
