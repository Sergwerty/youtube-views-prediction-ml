import { describe, expect, it } from 'vitest'
import { compact, findHashtags, formatDuration, impliedMonth, parseCount, parseDuration, sig3 } from './format'

describe('format', () => {
  it('formats counts like the reference result', () => {
    expect(compact(145993.2)).toBe('146K')
    expect(compact(37919.05)).toBe('37.9K')
    expect(compact(562084.4)).toBe('562K')
    expect(compact(4866.44)).toBe('4.9K')
    expect(compact(2_000_000)).toBe('2M')
    expect(sig3(145993.2)).toBe('146,000')
  })
  it('reads subscribers', () => {
    expect(parseCount('2M')).toBe(2_000_000)
    expect(parseCount('50K')).toBe(50_000)
    expect(parseCount('1.5m')).toBe(1_500_000)
    expect(parseCount('2,000,000')).toBe(2_000_000)
    expect(parseCount('lots')).toBeNull()
  })
  it('reads durations', () => {
    expect(parseDuration('15:00')).toBe(900)
    expect(parseDuration('15')).toBe(900)
    expect(parseDuration('1:02:30')).toBe(3750)
    expect(parseDuration('5:75')).toBeNull()
    expect(formatDuration(900)).toBe('15:00')
  })
  it('finds hashtags', () => {
    expect(findHashtags('to spaghettification. #space #science')).toEqual(['#space', '#science'])
  })
  it('derives the upload month', () => {
    expect(impliedMonth(30, new Date(2026, 11, 15))).toBe(11)
  })
})
