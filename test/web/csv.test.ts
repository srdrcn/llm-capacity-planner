import { describe, expect, it } from 'vitest';
import { parseCsv } from '../../src/web/csv';

describe('parseCsv', () => {
  it('reads quoted fields, short rows and both line ends', () => {
    expect(parseCsv('a,b\r\n"x, ""y""\nz",2\n3\n')).toEqual([
      { a: 'x, "y"\nz', b: '2' },
      { a: '3', b: '' },
    ]);
  });

  it('other separators, where the comma is the decimal mark', () => {
    expect(parseCsv('a;b\n1,5;2\n', ';')).toEqual([{ a: '1,5', b: '2' }]);
    expect(parseCsv('a\tb\n1;5\t"2\t3"\n', '\t')).toEqual([{ a: '1;5', b: '2\t3' }]);
  });

  it('leaves out empty lines, and has no rows without a second one', () => {
    expect(parseCsv('a,b\n\n1,2\n,\n')).toEqual([{ a: '1', b: '2' }]);
    expect(parseCsv('a,b')).toEqual([]);
    expect(parseCsv('')).toEqual([]);
  });
});
