/**
 * What an hour of a card costs at the clouds that rent it: GetDeploying's open dataset, the published prices of more
 * than a hundred providers read once a day (CC BY 4.0, https://getdeploying.com/dataset/gpu-prices).
 */
import { parseCsv } from './csv';

export const RENTS_URL = 'https://getdeploying.com/dataset/gpu-prices/weekly.csv';

export interface Rent {
  /** Dollars for an hour of one card, without a contract: the cheapest offer of a typical day, and the middle provider's. */
  low: number;
  usual: number;
  clouds: number;
}

/** A card nobody has offered for so long is no longer rented out, days. */
const GONE = 35;

/** The latest price of every card, by the dataset's name for it ("nvidia-rtx-pro-6000"). */
export function rentsOf(csv: string): Map<string, Rent> {
  const [head, ...lines] = csv.split('\n');
  const rows = parseCsv([head, ...lines.filter((l) => l.includes(',ON_DEMAND,'))].join('\n'));
  const week = (r: (typeof rows)[number]) => Date.parse(r.date ?? '');
  const newest = Math.max(...rows.map(week).filter((t) => !Number.isNaN(t)));
  const out = new Map<string, Rent & { at: number }>();
  for (const r of rows) {
    const rent = { low: Number(r.min_price), usual: Number(r.provider_median_price), clouds: Number(r.provider_count), at: week(r) };
    if (r.gpu_slug && rent.low > 0 && rent.usual > 0 && rent.at > newest - GONE * 86_400_000 && rent.at > (out.get(r.gpu_slug)?.at ?? 0)) out.set(r.gpu_slug, rent);
  }
  return new Map([...out].map(([name, { at: _, ...rent }]) => [name, rent]));
}

/** Reads the prices; the answer finds the one of a card by its name. Nothing is found when the dataset cannot be read. */
export async function rentals(get: typeof fetch): Promise<(isCard: (name: string) => boolean) => Rent | undefined> {
  const rents = await get(RENTS_URL).then(async (res) => (res.ok ? rentsOf(await res.text()) : new Map<string, Rent>())).catch(() => new Map<string, Rent>());
  // The older workstation cards go without their family's name there: "nvidia-a6000" is the RTX A6000.
  const names = [...rents].map(([slug, rent]) => [slug.replace(/^nvidia-(?=a\d{4}$)/, 'nvidia-rtx-'), rent] as const);
  return (isCard) => names.find(([name]) => name.startsWith('nvidia-') && isCard(name))?.[1];
}
