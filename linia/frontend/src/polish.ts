// Polish plural forms: 1 strona, 2-4 strony, 5+ stron (but 12-14 stron).

export function plural(count: number, one: string, few: string, many: string): string {
  if (count === 1) {
    return one
  }
  const lastDigit = count % 10
  const lastTwoDigits = count % 100
  const isTeen = lastTwoDigits >= 12 && lastTwoDigits <= 14
  if (lastDigit >= 2 && lastDigit <= 4 && !isTeen) {
    return few
  }
  return many
}
