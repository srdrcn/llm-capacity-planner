/**
 * What an hour of a card costs at the clouds that rent it, from the price lists the open project SkyPilot collects from
 * the clouds themselves every few hours. Only the small lists are read: one line for each kind of machine and region.
 */
import { parseCsv } from './csv';

const LISTS = 'https://raw.githubusercontent.com/skypilot-org/skypilot-catalog/master/catalogs/v8';
/** The clouds whose lists are small and hold cards like these; one that is gone is left out. */
export const CLOUDS = ['hyperstack', 'lambda', 'nebius', 'primeintellect', 'scaleway', 'seeweb', 'shadeform', 'upcloud', 'verda', 'yotta'] as const;

export interface Rent {
  /** Dollars for an hour of one card: the lowest cloud's, and the middle one's. */
  low: number;
  usual: number;
  clouds: number;
}

interface Offer {
  name: string;
  /** Memory of one card; 0 when the list does not say. */
  memoryGB: number;
  usd: number;
}

/** Memory of one card: the lists give it in MiB or in GB, for one card or for all of them. */
function memoryOf(info: string, cards: number): number {
  const size = Number(/SizeInMiB\W+(\d+)/.exec(info)?.[1] ?? 0);
  const gb = size > 1000 ? size / 1024 : size;
  return gb > 300 ? gb / cards : gb;
}

/** The machines of a list, each at its price for one card. */
export function offersOf(csv: string): Offer[] {
  return parseCsv(csv).flatMap((r) => {
    const [cards, usd] = [Number(r.AcceleratorCount), Number(r.Price)];
    return r.AcceleratorName && cards >= 1 && usd > 0 ? [{ name: r.AcceleratorName, memoryGB: memoryOf(r.GpuInfo ?? '', cards), usd: usd / cards }] : [];
  });
}

/** Reads the lists; the answer finds the price of a card by its memory and name. Clouds that do not answer are left out. */
export async function rentals(get: typeof fetch): Promise<(memoryGB: number, isCard: (name: string) => boolean) => Rent | undefined> {
  const lists = await Promise.all(
    CLOUDS.map(async (cloud) => {
      try {
        const res = await get(`${LISTS}/${cloud}/vms.csv`);
        return res.ok ? offersOf(await res.text()) : [];
      } catch {
        return [];
      }
    }),
  );
  return (memoryGB, isCard) => {
    const cheapest = lists.flatMap((offers) => {
      const own = offers.filter((o) => isCard(o.name) && (o.memoryGB === 0 || Math.abs(o.memoryGB / memoryGB - 1) < 0.2)).map((o) => o.usd);
      return own.length ? [Math.min(...own)] : [];
    });
    if (cheapest.length === 0) return undefined;
    cheapest.sort((a, b) => a - b);
    return { low: cheapest[0] as number, usual: cheapest[Math.floor((cheapest.length - 1) / 2)] as number, clouds: cheapest.length };
  };
}
