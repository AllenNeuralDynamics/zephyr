import { describe, expect, it } from "vitest";
import { TRAIN_LIST } from "@/mocks/train";
import { ApiError, openProject } from "../api";
import { createList, getBoxes, getLists, setBoxSize } from "./lists";

describe("lists client", () => {
  it("reads a list's crops, changes their size, and maps list_exists to ApiError", async () => {
    await openProject("/home/ana/projects/df-side-camera");
    expect((await getLists()).map((l) => l.name)).toEqual([TRAIN_LIST]);
    const boxes = await getBoxes(TRAIN_LIST);
    expect((await setBoxSize(TRAIN_LIST, { delta: 8 })).box_size).toBe(boxes.box_size + 8);
    const e = await createList({ name: TRAIN_LIST, folder: "/home/ana/videos/2024-05-sessions", glob: "80*_FaceCamera.mp4" }).catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect((e as ApiError).reason).toBe("list_exists");
  });
});
