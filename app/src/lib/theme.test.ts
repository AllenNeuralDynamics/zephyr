import { describe, expect, it } from "vitest";
import { alpha, THEME } from "./theme";

describe("theme", () => {
  it("gives a colour an opacity", () => {
    expect(alpha(THEME.accent, 0.18)).toBe("rgba(108,196,255,0.18)");
    expect(alpha(THEME.raise, 0.55)).toBe("rgba(29,32,36,0.55)");
  });
});
