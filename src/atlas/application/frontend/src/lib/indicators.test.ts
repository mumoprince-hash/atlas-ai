// Unit tests for the multi-symbol compare transform (Task 2).
// normalizePercent anchors a price series at 0% on the first valid bar so
// instruments with different price scales can be overlaid on a common axis.
import { describe, it, expect } from "vitest";
import { normalizePercent } from "./indicators";

describe("normalizePercent", () => {
  it("anchors the first valid bar at 0 and computes percentage change", () => {
    const out = normalizePercent([100, 110, 105]);
    expect(out[0]).toBe(0);
    expect(out[1]).toBeCloseTo(10, 5);
    expect(out[2]).toBeCloseTo(5, 5);
  });

  it("skips leading NaN and anchors on the first valid value", () => {
    const out = normalizePercent([NaN, NaN, 50, 55]);
    expect(Number.isNaN(out[0])).toBe(true);
    expect(Number.isNaN(out[1])).toBe(true);
    expect(out[2]).toBe(0);
    expect(out[3]).toBeCloseTo(10, 5);
  });

  it("keeps a perfectly flat series at 0%", () => {
    expect(normalizePercent([42, 42, 42])).toEqual([0, 0, 0]);
  });

  it("reports declines as negative percentages", () => {
    const out = normalizePercent([200, 180]);
    expect(out[0]).toBe(0);
    expect(out[1]).toBeCloseTo(-10, 5);
  });

  it("never divides by a zero base", () => {
    const out = normalizePercent([0, 1, 2]);
    expect(out[0]).toBe(0);
    expect(Number.isNaN(out[1])).toBe(true);
    expect(Number.isNaN(out[2])).toBe(true);
  });

  it("returns an aligned array of the same length as the input", () => {
    const input = [10, 11, 12, 13, 14];
    const out = normalizePercent(input);
    expect(out.length).toBe(input.length);
    expect(out.every((v) => typeof v === "number")).toBe(true);
  });
});
