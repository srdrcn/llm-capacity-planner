/**
 * Rows of a CSV text (RFC 4180: quoted fields may hold separators, quotes and newlines) by column name. `by`: what
 * separates the fields; Excel writes semicolons where the comma is the decimal mark.
 */
export function parseCsv(text: string, by: ',' | ';' | '\t' = ','): Record<string, string>[] {
  const rows: string[][] = [[]];
  for (const m of text.matchAll(new RegExp(`("(?:[^"]|"")*"|[^"${by}\\r\\n]*)(${by}|\\r?\\n|$)`, 'g'))) {
    const raw = m[1] as string;
    (rows.at(-1) as string[]).push(raw.startsWith('"') ? raw.slice(1, -1).replace(/""/g, '"') : raw);
    if (m[2] !== by) rows.push([]);
  }
  const [head, ...body] = rows.filter((r) => r.some((c) => c !== ''));
  return body.map((r) => Object.fromEntries((head as string[]).map((h, i) => [h, r[i] ?? ''])));
}
