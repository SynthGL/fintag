import { NextRequest, NextResponse } from "next/server";
import { getCompanyIndex } from "@/lib/db";

export async function GET(req: NextRequest) {
  const name = req.nextUrl.searchParams.get("name");
  if (!name) {
    return NextResponse.json({ error: "Missing ?name= parameter" }, { status: 400 });
  }

  const index = getCompanyIndex();
  const query = name.toLowerCase();
  const results = index
    .filter((co) => String(co.name).toLowerCase().includes(query))
    .slice(0, 20);

  return NextResponse.json({ results });
}
