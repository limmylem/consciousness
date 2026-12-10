/** Local-first persistence in IndexedDB (Dexie). One key-value table. */
import Dexie, { type Table } from 'dexie';

interface Row {
  key: string;
  value: unknown;
}

class AcademyDB extends Dexie {
  kv!: Table<Row, string>;
  constructor() {
    super('blackjack-academy');
    this.version(1).stores({ kv: 'key' });
  }
}

let db: AcademyDB | null = null;
function getDb(): AcademyDB | null {
  if (typeof indexedDB === 'undefined') return null;
  db ??= new AcademyDB();
  return db;
}

export async function load<T>(key: string): Promise<T | undefined> {
  const d = getDb();
  if (!d) return undefined;
  try {
    const row = await d.kv.get(key);
    return row?.value as T | undefined;
  } catch {
    return undefined;
  }
}

export async function save(key: string, value: unknown): Promise<void> {
  const d = getDb();
  if (!d) return;
  try {
    await d.kv.put({ key, value });
  } catch {
    // Storage can be unavailable (private mode, sandboxed embeds): keep working in memory.
  }
}

export async function exportAll(): Promise<Record<string, unknown>> {
  const d = getDb();
  if (!d) return {};
  const rows = await d.kv.toArray();
  return Object.fromEntries(
    rows.filter((r) => !r.key.startsWith('cache:')).map((r) => [r.key, r.value]),
  );
}

export async function importAll(data: Record<string, unknown>): Promise<void> {
  const d = getDb();
  if (!d) return;
  await d.transaction('rw', d.kv, async () => {
    for (const [key, value] of Object.entries(data)) await d.kv.put({ key, value });
  });
}

export async function deleteAll(): Promise<void> {
  const d = getDb();
  if (!d) return;
  await d.kv.clear();
}
